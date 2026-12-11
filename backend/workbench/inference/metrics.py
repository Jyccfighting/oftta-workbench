"""Metrics computed only after each algorithm has predicted the same input batch."""
import numpy as np


class Tracker:
    def __init__(self, classes):
        self.matrix = np.zeros((classes, classes), dtype=np.int64)
        self.corrected = 0
        self.regressed = 0
        self.total_ms = 0.

    def add(self, truth, prediction, baseline, elapsed):
        hits = prediction == truth
        baseline_hits = baseline == truth
        np.add.at(self.matrix, (truth, prediction), 1)
        self.corrected += int(np.sum(hits & ~baseline_hits))
        self.regressed += int(np.sum(~hits & baseline_hits))
        self.total_ms += elapsed
        diagonal = np.diag(self.matrix)
        counts = self.matrix.sum(axis=0) + self.matrix.sum(axis=1)
        f1 = np.divide(2 * diagonal, counts, out=np.zeros(len(counts)), where=counts > 0)
        return {
            "accuracy": float(diagonal.sum() / self.matrix.sum()), "macro_f1": float(f1.mean()),
            "batch_accuracy": float(hits.mean()), "confusion": self.matrix.tolist(),
            "latency_ms": elapsed, "total_ms": self.total_ms, "corrected": self.corrected,
            "regressed": self.regressed,
        }
