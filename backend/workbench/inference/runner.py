"""Independent adaptation state per method, with every method seeing identical windows."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from algorithm.models.cnn import CNN_OPPORTUNITY, CNN_UCI, CNN_UNIMIB
from algorithm.TTA import setup
from ..domain.catalog import METHODS, PROTOTYPES, dataset_for_domain
from ..domain.signals import checkpoint, load_domain
from .metrics import Tracker

BACKBONES = {"uci": CNN_UCI, "oppo": CNN_OPPORTUNITY, "unimib": CNN_UNIMIB}
PROBABILITY_OUTPUT = {"TAST", "TAST-BN"}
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
            self.model = setup.get_adaptation(args, backbone).eval()
        if name in {"TAST", "TAST-BN"}:
            self.model.k = config.tast_neighbors
        if name == "OFTTA":
            layers = [layer for layer in self.model.modules() if isinstance(layer, setup.oftta.Weighted_BN)]
            self.priors = np.geomspace(config.source_prior, config.source_top_prior, len(layers)).tolist()
            for layer, prior in zip(layers, self.priors):
                layer.prior = prior
            self.model.classifier.register_forward_hook(self.observe_classifier)

    def observe_classifier(self, module, inputs, output):
        self.logits = output.detach()

    @torch.no_grad()
    def predict(self, x):
        self.logits = None
        start = perf_counter()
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
        if self.name in PROTOTYPES:
            diagnostics["supports"] = self.model.labels.argmax(dim=1).bincount(minlength=self.model.num_classes).tolist()
            diagnostics["support_limit"] = self.model.filter_K
        if self.priors:
            diagnostics["priors"] = self.priors
            diagnostics["support_changes"] = self.model.support_changes
        return output_data, diagnostics, latency


class InferenceRun:
    def __init__(self, config):
        self.config = config
        self.x, self.y = load_domain(config.dataset, config.target)
        self.order = np.arange(len(self.x))
        if config.order == "reverse":
            self.order = self.order[::-1]
        if config.order == "shuffle":
            self.order = np.random.default_rng(config.seed).permutation(self.order)

        spec = dataset_for_domain(config.dataset, config.target)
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
        outputs = {name: method.predict(data) for name, method in self.methods.items()}
        truth = self.y[indices]
        baseline = np.asarray(outputs["ERM"][0]["prediction"])
        stats = {}
        windows = [{"index": int(index), "truth": int(label), "predictions": {}}
                   for index, label in zip(indices, truth)]
        for name, (pred, diagnostics, elapsed) in outputs.items():
            stats[name] = {**self.trackers[name].add(truth, np.asarray(pred["prediction"]), baseline, elapsed),
                           **diagnostics}
            for i, window in enumerate(windows):
                window["predictions"][name] = {field: values[i] for field, values in pred.items()}
        return {"number": number, "start": offset, "end": offset + len(indices),
                "metrics": stats, "windows": windows}
