"""Independent adaptation state per method, with every method seeing identical windows."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from algorithm.models.cnn import CNN_OPPORTUNITY, CNN_UCI, CNN_UNIMIB
from algorithm.TTA import setup
from data_processing.orientation import (
    UCI_STANDING_LABEL, calibration_rotations, gravity_direction, rotate_uci_windows,
)
from data_processing.stream_faults import FaultStream
from TTA.adapt_algorithm.oftta import Weighted_BN as LocalWeightedBN
from TTA.setup import setup_oftta
from ..domain.catalog import METHODS, OFTTA_VARIANTS, ORIENTATION_METHOD, PROTOTYPES, dataset_for_domain
from ..domain.signals import checkpoint, experiment_split, load_domain
from .metrics import Tracker

BACKBONES = {"uci": CNN_UCI, "oppo": CNN_OPPORTUNITY, "unimib": CNN_UNIMIB}
PROBABILITY_OUTPUT = {"TAST", "TAST-BN", "OFTTA-GRAPH"}
torch.set_num_threads(min(4, torch.get_num_threads()))


class Method:
    def __init__(self, name, backbone, config):
        self.name = name
        self.logits = None
        self.model = backbone
        self.priors = []
        if name != "ERM":
            args = SimpleNamespace(dataset=config.dataset, adaption=METHODS[name],
                                   filter_K=config.support_limit, lr=config.learning_rate)
            if name in OFTTA_VARIANTS:
                vars(args).update(
                    stat_shrinkage=8.0, temporal_correlation=True, flat_channel_fraction=0.20,
                    spike_threshold=30.0, graph_memory=128, graph_neighbors=5,
                    graph_min_similarity=0.8, graph_steps=3, graph_mix=0.35,
                    readout_temperature=10.0, **OFTTA_VARIANTS[name]
                )
                self.model = setup_oftta(args, backbone).eval()
            else:
                self.model = setup.get_adaptation(args, backbone).eval()
        if name in {"TAST", "TAST-BN"}:
            self.model.k = config.tast_neighbors
        if name == "OFTTA" or name in OFTTA_VARIANTS:
            norm_types = (setup.oftta.Weighted_BN, LocalWeightedBN)
            layers = [layer for layer in self.model.modules() if isinstance(layer, norm_types)]
            self.priors = np.geomspace(config.source_prior, config.source_top_prior, len(layers)).tolist()
            for layer, prior in zip(layers, self.priors):
                layer.prior = prior
            self.model.classifier.register_forward_hook(self.observe_classifier)

    def observe_classifier(self, module, inputs, output):
        self.logits = output.detach()

    @torch.no_grad()
    def predict(self, x, correction=None):
        self.logits = None
        start = perf_counter()
        if correction is not None:
            x = rotate_uci_windows(x, correction)
        output = self.model(x)
        latency = (perf_counter() - start) * 1000
        if isinstance(output, tuple):
            output = output[0]
        if not torch.isfinite(output).all():
            raise ValueError(f"{self.name} 返回了非有限预测值")
        probability = output.detach() if self.name in PROBABILITY_OUTPUT else output.detach().softmax(dim=1)
        output_data = {
            "prediction": probability.argmax(dim=1).tolist(),
            "probability": probability.tolist(),
            "entropy": (-(probability * probability.clamp_min(1e-30).log()).sum(dim=1)).tolist(),
        }
        if self.logits is not None:
            output_data["pseudo"] = self.logits.argmax(dim=1).tolist()
        diagnostics = {}
        flagged = getattr(self.model, "last_fault_mask", None)
        if flagged is not None:
            output_data["fault_flagged"] = flagged.tolist()
            diagnostics["flagged_windows"] = int(flagged.sum())
        if self.name in PROTOTYPES:
            diagnostics["supports"] = self.model.labels.argmax(dim=1).bincount(minlength=self.model.num_classes).tolist()
            diagnostics["support_limit"] = self.model.filter_K
        if self.priors:
            diagnostics["priors"] = self.priors
            if hasattr(self.model, "support_changes"):
                diagnostics["support_changes"] = self.model.support_changes
        return output_data, diagnostics, latency


class InferenceRun:
    def __init__(self, config):
        self.config = config
        self.x, self.y = load_domain(config.dataset, config.target)
        calibration, self.order = experiment_split(config, self.y)
        spec = dataset_for_domain(config.dataset, config.target)
        self.injected = self.correction = None
        if calibration is not None:
            standing = []
            for domain in spec.domains:
                if domain != config.target:
                    windows, labels = load_domain(config.dataset, domain)
                    standing.append(windows[labels == UCI_STANDING_LABEL])
            reference = gravity_direction(torch.from_numpy(np.concatenate(standing)))
            self.injected, self.correction = calibration_rotations(
                torch.from_numpy(self.x[calibration].copy()),
                reference, config.orientation_degrees, config.orientation_axis
            )
        if config.order == "reverse":
            self.order = self.order[::-1]
        if config.order == "shuffle":
            self.order = np.random.default_rng(config.seed).permutation(self.order)
        self.fault_stream = None
        if config.stream_fault != "none":
            self.fault_stream = FaultStream(config.stream_fault, len(self.order), 0.25, config.seed)

        self.trackers = {method: Tracker(len(spec.activities)) for method in config.methods}
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            base = BACKBONES[config.dataset]().eval().requires_grad_(False)
            weights = torch.load(checkpoint(config.dataset, config.target), map_location="cpu", weights_only=True)
            base.load_state_dict(weights["model_state_dict"], strict=True)
            self.methods = {}
            for name in config.methods:
                # Seed each method independently so selection order cannot change initialization.
                torch.manual_seed(config.seed)
                self.methods[name] = Method(name, base if name == "ERM" else deepcopy(base), config)

    def batch(self, offset, number):
        indices = self.order[offset:offset + self.config.batch_size]
        data = torch.from_numpy(self.x[indices]).unsqueeze(1)
        if self.injected is not None:
            data = rotate_uci_windows(data, self.injected)
        fault_phase = None
        if self.fault_stream is not None:
            fault_phase = self.fault_stream.apply(data, offset).tolist()
        outputs = {
            name: method.predict(data, self.correction if name == ORIENTATION_METHOD else None)
            for name, method in self.methods.items()
        }
        truth = self.y[indices]
        baseline = np.asarray(outputs["ERM"][0]["prediction"])
        stats = {}
        windows = [{"index": int(index), "truth": int(label), "predictions": {}}
                   for index, label in zip(indices, truth)]
        if fault_phase is not None:
            for window, phase in zip(windows, fault_phase):
                window["fault_phase"] = ("clean", "fault", "recovery")[phase]
        for name, (pred, diagnostics, elapsed) in outputs.items():
            stats[name] = {**self.trackers[name].add(truth, np.asarray(pred["prediction"]), baseline, elapsed),
                           **diagnostics}
            for i, window in enumerate(windows):
                window["predictions"][name] = {field: values[i] for field, values in pred.items()}
        return {"number": number, "start": offset, "end": offset + len(indices),
                "metrics": stats, "windows": windows}
