from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn as nn

from evaluation import FaultStream, compare_readouts
from TTA.adapt_algorithm.oftta import OFTTA, Weighted_BN, configure_model
from TTA.adapt_algorithm.oftta_stream import (
    distinct_supports, prototype_history_weight, repair_sensor_windows, target_stat_weight
)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        self.classifier = nn.Linear(4, 6)

    def forward(self, windows):
        features = self.norm(windows).mean(dim=(1, 2))
        return self.classifier(features), features


class OFTTAInnovationTests(unittest.TestCase):
    def test_correlation_reduces_weight_at_fixed_batch_size(self):
        consecutive = torch.arange(16, dtype=torch.float32).reshape(16, 1, 1, 1)
        order = torch.stack((torch.arange(8), torch.arange(15, 7, -1)), dim=1).flatten()
        alternating = consecutive[order]
        valid = torch.ones(16, dtype=torch.bool)
        self.assertLess(target_stat_weight(consecutive, valid, 8), target_stat_weight(alternating, valid, 8))
        self.assertEqual(target_stat_weight(consecutive, ~valid, 8).item(), 0)
        torch.testing.assert_close(
            target_stat_weight(consecutive, valid, 8, use_correlation=False), torch.tensor(16 / 24)
        )

    def test_duplicate_keeps_more_confident_sample_without_removing_other_classes(self):
        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [1., 0.]])
        classes = torch.tensor([0, 0, 0, 1])
        entropies = torch.tensor([0.7, 0.1, 0.3, 0.2])
        retained = distinct_supports(features, classes, entropies, 2, 3, 0.98)
        self.assertEqual(retained.tolist(), [1, 2, 3])

    def test_flatline_spike_and_nonfinite_windows_are_flagged(self):
        windows = torch.linspace(-1, 1, 12).view(1, 1, 12, 1).expand(4, 1, 12, 4).clone()
        windows[1, :, :, 0] = 2
        windows[2, :, 5, 3] = 100
        windows[3, :, 5, 2] = torch.nan
        repaired, flagged = repair_sensor_windows(windows, 0.20, 30)
        self.assertEqual(flagged.tolist(), [False, True, True, True])
        self.assertTrue(repaired.isfinite().all())
        self.assertTrue(torch.equal(repaired[0], windows[0]))
        self.assertTrue(repaired[1, :, :, 0].eq(0).all())
        self.assertLess(repaired[2, 0, 5, 3].abs().item(), 1)

    def test_trusted_batch_norm_ignores_other_windows(self):
        norm = Weighted_BN(nn.BatchNorm2d(1), prior=0.10)
        clean = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4, 1)
        expected = norm(clean)
        norm.target_indices = torch.tensor([0])
        mixed = torch.cat([clean, torch.full_like(clean, 999)])
        torch.testing.assert_close(norm(mixed)[:1], expected)
        norm.target_indices = torch.tensor([], dtype=torch.long)
        torch.testing.assert_close(norm(mixed), mixed / norm.running_std)

    def test_fully_flagged_batch_predicts_without_updating_supports(self):
        args = SimpleNamespace(
            dataset="uci", filter_K=25, prototype_guard=True, prototype_dedup=True,
            prototype_margin=0, prototype_similarity=0.98, fault_guard=True,
            flat_channel_fraction=0.2, spike_threshold=30,
        )
        torch.manual_seed(10)
        backbone = configure_model(TinyBackbone())
        model = OFTTA(args, backbone, torch.optim.Adam(backbone.parameters()))
        normal = torch.arange(64, dtype=torch.float32).view(4, 1, 4, 4) / 64
        model(normal)
        self.assertTrue(model.supports.size(0))
        before = model.supports.clone()
        prediction = model(torch.zeros_like(normal))
        self.assertEqual(prediction.shape, (4, 6))
        self.assertFalse(prediction.requires_grad)
        self.assertTrue(prediction.isfinite().all())
        self.assertTrue(model.last_fault_mask.all())
        self.assertTrue(torch.equal(before, model.supports))
        self.assertIsNone(model.norms[0].target_indices)

    def test_injection_is_reproducible_across_batch_boundaries(self):
        for fault in ("dropout", "stuck", "spike"):
            with self.subTest(fault=fault):
                windows = torch.arange(12 * 6 * 4, dtype=torch.float32).view(12, 1, 6, 4) + 1
                complete, chunks = windows.clone(), windows.clone()
                full_stream = FaultStream(fault, 12, 0.25, 10)
                chunk_stream = FaultStream(fault, 12, 0.25, 10)
                phases = full_stream.apply(complete, 0)
                for start in (0, 5, 10):
                    chunk_stream.apply(chunks[start:start + 5], start)
                self.assertTrue(torch.equal(complete, chunks))
                self.assertTrue(torch.equal(complete[phases != 1], windows[phases != 1]))
                self.assertTrue(torch.all((complete[phases == 1] != windows[phases == 1]).flatten(1).any(1)))

    def test_late_class_can_enter_even_if_it_resembles_an_existing_prototype(self):
        args = SimpleNamespace(
            dataset="uci", filter_K=25, prototype_guard=True, prototype_dedup=True,
            prototype_margin=0.05, prototype_similarity=0.98,
        )
        backbone = TinyBackbone()
        backbone.norm = nn.Identity()
        with torch.no_grad():
            backbone.classifier.weight.zero_()
            backbone.classifier.bias.zero_()
            backbone.classifier.weight[0, 0] = 4
            backbone.classifier.weight[1, 1] = 30
        configure_model(backbone)
        model = OFTTA(args, backbone, torch.optim.Adam(backbone.parameters()))
        model(torch.tensor([[[[1., 0., 0., 0.]]]]))
        self.assertFalse(model.labels[:, 1].any())
        prediction = model(torch.tensor([[[[1., 0.25, 0., 0.]]]]))
        self.assertTrue(model.last_admission[0].item())
        self.assertEqual(prediction.argmax(dim=1).item(), 1)
        self.assertTrue(model.labels[:, 1].any())

    def test_readout_evidence_requires_prior_batches_and_stable_directions(self):
        features = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [1., 0.], [0., 1.], [1., 0.]])
        labels = nn.functional.one_hot(torch.tensor([0, 0, 0, 0, 1, 1]), num_classes=3)
        batches = torch.tensor([-1, 0, 0, 1, 0, 1])
        torch.testing.assert_close(
            prototype_history_weight(features, labels, batches, current_batch=1), torch.zeros(3)
        )
        torch.testing.assert_close(
            prototype_history_weight(features, labels, batches, current_batch=2),
            torch.tensor([1 / 3, 0., 0.])
        )

    def test_alternative_readouts_keep_identical_supports_and_reset_history(self):
        torch.manual_seed(11)
        backbone = TinyBackbone()
        backbone.norm = nn.Identity()
        models = {}
        for method in ("legacy", "frozen", "prototype", "fixed", "evidence"):
            args = SimpleNamespace(
                dataset="uci", filter_K=3, prototype_readout=method,
                readout_temperature=10, readout_mix=0.5,
            )
            network = configure_model(deepcopy(backbone))
            models[method] = OFTTA(args, network, torch.optim.Adam(network.parameters()))

        windows = torch.rand((4, 5, 1, 6, 4))
        for batch_index, batch in enumerate(windows):
            results = {method: model(batch) for method, model in models.items()}
            torch.testing.assert_close(results["legacy"], results["prototype"], rtol=0, atol=0)
            if batch_index < 2:
                torch.testing.assert_close(results["evidence"], results["frozen"].softmax(dim=1))
            for model in models.values():
                self.assertTrue(torch.equal(model.supports, models["legacy"].supports))
                self.assertTrue(torch.equal(model.labels, models["legacy"].labels))
                self.assertTrue(torch.equal(model.ent, models["legacy"].ent))
            self.assertEqual(models["evidence"].support_batches.shape, models["legacy"].ent.shape)

        models["evidence"].reset()
        self.assertTrue(models["evidence"].support_batches.eq(-1).all())
        self.assertEqual(models["evidence"].batch_index, 0)
        restarted = models["evidence"](windows[0])
        torch.testing.assert_close(restarted, backbone(windows[0])[0].softmax(dim=1))

    def test_readout_report_counts_disagreements_and_prediction_changes(self):
        report = compare_readouts(
            np.array([0, 1, 2, 1]), np.array([0, 1, 1, 0]),
            np.array([0, 0, 2, 0]), np.array([0, 1, 1, 2]),
        )
        self.assertEqual(report["disagreements"], 3)
        self.assertEqual(report["frozen_correct_on_disagreements"], 1)
        self.assertEqual(report["prototype_correct_on_disagreements"], 1)
        self.assertEqual(report["selected_correct_on_disagreements"], 1)
        self.assertEqual(report["corrected_frozen_predictions"], 1)
        self.assertEqual(report["regressed_frozen_predictions"], 1)


if __name__ == "__main__":
    unittest.main()
