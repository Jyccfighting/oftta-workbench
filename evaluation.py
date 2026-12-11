"""Evaluate ordered HAR windows and optionally inject a repeatable fault interval."""

from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score
import torch
from data_processing.orientation import rotate_uci_windows
from data_processing.stream_faults import FaultStream


def classification_metrics(target, prediction):
    metrics = {"windows": int(target.size)}
    if target.size:
        metrics["accuracy"] = float(np.mean(target == prediction))
        metrics["macro_f1"] = float(f1_score(
            target, prediction, labels=np.unique(target), average="macro", zero_division=0
        ))
    return metrics


def compare_readouts(target, selected, frozen, prototype):
    disagrees = frozen != prototype
    correct_frozen = frozen == target
    correct_prototype = prototype == target
    correct_selected = selected == target
    count = int(disagrees.sum())
    return {
        "disagreements": count,
        "frozen_correct_on_disagreements": int((correct_frozen & disagrees).sum()),
        "prototype_correct_on_disagreements": int((correct_prototype & disagrees).sum()),
        "selected_correct_on_disagreements": int((correct_selected & disagrees).sum()),
        "corrected_frozen_predictions": int((correct_selected & ~correct_frozen).sum()),
        "regressed_frozen_predictions": int((~correct_selected & correct_frozen).sum()),
    }


@torch.no_grad()
def evaluate(args, model, loader, rotation=None):
    model.eval()
    predictions, targets, phases, detections = [], [], [], []
    frozen_predictions, prototype_predictions = [], []
    latency_ms = []
    measure_latency = getattr(args, "measure_latency", False)
    weight_sum = 0.0
    admitted = admitted_correct = offset = 0
    stream = None
    if args.stream_fault != "none":
        stream = FaultStream(args.stream_fault, len(loader.dataset), args.fault_channel_fraction, args.seed)

    for image, target, _ in loader:
        image = image.to(args.device)
        if rotation is not None:
            image = rotate_uci_windows(image, rotation)
        if stream is not None:
            phases.append(stream.apply(image, offset).cpu())
        offset += image.size(0)

        if measure_latency:
            if image.is_cuda:
                torch.cuda.synchronize(image.device)
            start = perf_counter()
        output = model(image)
        if measure_latency:
            if image.is_cuda:
                torch.cuda.synchronize(image.device)
            latency_ms.append((perf_counter() - start) * 1000)
        if isinstance(output, tuple):
            output = output[0]
        predictions.append(output.argmax(dim=1).cpu())
        targets.append(target.reshape(-1).cpu())

        flagged = getattr(model, "last_fault_mask", None)
        if flagged is not None:
            detections.append(flagged.cpu())
        admission = getattr(model, "last_admission", None)
        if admission is not None:
            kept, classes = admission
            kept = kept.cpu()
            admitted += int(kept.sum())
            admitted_correct += int((kept & (classes.cpu() == targets[-1])).sum())
        readout = getattr(model, "last_readout", None)
        if readout is not None:
            frozen, prototype, weights = readout
            frozen_predictions.append(frozen.cpu())
            prototype_predictions.append(prototype.cpu())
            if weights is not None:
                weight_sum += weights.mean().item() * image.size(0)

    if not predictions:
        raise ValueError("The target dataset has no windows to evaluate.")
    prediction = torch.cat(predictions).numpy()
    target = torch.cat(targets).numpy()
    metrics = classification_metrics(target, prediction)
    if latency_ms:
        timed = latency_ms[1:] or latency_ms
        metrics["latency_ms"] = {
            "batches": len(timed),
            "median": float(np.median(timed)),
            "p95": float(np.percentile(timed, 95)),
        }
    if frozen_predictions:
        metrics["readout"] = compare_readouts(
            target, prediction, torch.cat(frozen_predictions).numpy(),
            torch.cat(prototype_predictions).numpy()
        )
        if model.prototype_readout == "evidence":
            metrics["readout"]["mean_prototype_weight"] = weight_sum / target.size
    if getattr(model, "prototype_guard", False):
        metrics["admission"] = {
            "candidates": int(target.size), "accepted": admitted,
            "accuracy": admitted_correct / admitted if admitted else None,
        }
    flagged = torch.cat(detections).numpy() if detections else None
    if flagged is not None:
        metrics["flagged_windows"] = int(flagged.sum())
    if phases:
        metrics["phases"] = {}
        phase_ids = torch.cat(phases).numpy()
        for index, phase in enumerate(("clean", "fault", "recovery")):
            mask = phase_ids == index
            section = classification_metrics(target[mask], prediction[mask])
            if flagged is not None:
                section["flagged_windows"] = int(flagged[mask].sum())
            metrics["phases"][phase] = section
    return metrics
