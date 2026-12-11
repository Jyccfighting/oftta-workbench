import math
from types import SimpleNamespace
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from data_processing.orientation import (
    align_gravity, gravity_direction, rodrigues, rotate_uci_windows, setup_orientation_evaluation
)
from TTA.adapt_algorithm.oftta_graph import CrossBatchGraph, cross_batch_neighbors


class CrossBatchGraphTests(unittest.TestCase):
    def test_neighbors_come_from_distinct_batches_and_require_similarity(self):
        scores = torch.tensor([[0.98, 0.97, 0.88, 0.81]])
        indices, weights = cross_batch_neighbors(scores, torch.tensor([0, 0, 1, 2]), 2, 0.9)
        self.assertEqual(indices.tolist(), [[0, 2]])
        self.assertGreater(weights[0, 0].item(), 0)
        self.assertEqual(weights[0, 1].item(), 0)

    def test_graph_can_use_two_hop_evidence_with_one_query(self):
        plain = CrossBatchGraph(12, 2, 0.93, 3, 0.5, 1.0)
        graph = CrossBatchGraph(12, 2, 0.93, 3, 0.5, 1.0)
        directions = torch.deg2rad(torch.tensor([0.0, 18.0, 36.0]))
        features = torch.stack((directions.cos(), directions.sin()), dim=1)
        scores = torch.tensor([[2.0, -2.0], [0.10, 0.15], [0.0, 0.25]])
        for batch in range(3):
            prediction_knn = plain.predict(features[batch:batch+1], scores[batch:batch+1], batch, None, "knn")
            prediction_graph = graph.predict(features[batch:batch+1], scores[batch:batch+1], batch, None, "graph")
            self.assertTrue(torch.equal(plain.probabilities, graph.probabilities))
        self.assertGreater(prediction_graph[0, 0].item(), prediction_knn[0, 0].item())
        torch.testing.assert_close(prediction_graph.sum(dim=1), torch.ones(1))

    def test_cache_respects_capacity_and_excludes_flagged_windows(self):
        graph = CrossBatchGraph(4, 2, 0.8, 3, 0.35, 10)
        features = torch.eye(2)
        scores = torch.eye(2)
        for batch in range(6):
            graph.predict(features, scores, batch, torch.tensor([False, True]), "graph")
        self.assertEqual(graph.batches.tolist(), [2, 3, 4, 5])
        torch.testing.assert_close(graph.features, features[1].expand(4, -1))
        graph.reset()
        self.assertIsNone(graph.features)


class OrientationTests(unittest.TestCase):
    def test_align_gravity_is_proper_rotation_for_opposing_axes(self):
        g = torch.tensor([0., 0., 1.], dtype=torch.float64)
        rotation = align_gravity(-g, g)
        torch.testing.assert_close(rotation @ -g, g)
        torch.testing.assert_close(rotation.T @ rotation, torch.eye(3, dtype=g.dtype))
        torch.testing.assert_close(torch.det(rotation), torch.ones((), dtype=g.dtype))

    def test_standing_alignment_corrects_tilt_with_all_triads(self):
        windows = torch.tensor([[[[1., 0., 0., 0., 1., 0., 1., 0., 1.]]]])
        reference = gravity_direction(windows)
        angle = math.pi / 3
        tilt = rodrigues(torch.tensor([1., 0., 0.], dtype=torch.float64), math.sin(angle), math.cos(angle))
        tilted = rotate_uci_windows(windows, tilt)
        alignment = align_gravity(gravity_direction(tilted), reference)
        torch.testing.assert_close(rotate_uci_windows(tilted, alignment), windows, atol=1e-6, rtol=0)
        yaw = rodrigues(reference, math.sin(angle), math.cos(angle))
        torch.testing.assert_close(gravity_direction(rotate_uci_windows(windows, yaw)), reference)

    def test_calibration_and_overlapping_neighbors_are_held_out(self):
        labels = torch.tensor([0, 0, 4, 4, 4, 0, 0, 0])
        windows = torch.zeros((8, 1, 128, 9))
        windows[..., 8] = 1
        dataset = TensorDataset(windows, labels, torch.zeros(8))
        dataset.labels = labels
        loader = DataLoader(dataset, batch_size=2)
        args = SimpleNamespace(
            orientation_calibration_windows=3, orientation_axis="tilt",
            orientation_degrees=60, orientation_correction="estimated",
        )
        evaluation, rotation, metadata = setup_orientation_evaluation(args, loader, loader)
        self.assertEqual(evaluation.dataset.indices, [0, 6, 7])
        self.assertEqual(metadata["calibration_start"], 2)
        self.assertEqual(metadata["excluded_adjacent_windows"], 2)
        torch.testing.assert_close(rotation, torch.eye(3, dtype=rotation.dtype), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
