from __future__ import annotations

import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from orgc import depth_h_markov_measures, orgc


class ORGCTests(unittest.TestCase):
    def test_depth_one_measure(self) -> None:
        graph = nx.path_graph(3)
        measures = depth_h_markov_measures(graph, alpha=0.5, depth=1)
        self.assertAlmostEqual(measures[0][0], 0.5)
        self.assertAlmostEqual(measures[0][1], 0.5)
        self.assertAlmostEqual(sum(measures[0].values()), 1.0)

    def test_depth_two_nonbacktracking_measure(self) -> None:
        graph = nx.path_graph(3)
        measures = depth_h_markov_measures(graph, alpha=0.5, depth=2)
        self.assertAlmostEqual(measures[0][0], 0.5)
        self.assertAlmostEqual(measures[0][1], 0.25)
        self.assertAlmostEqual(measures[0][2], 0.25)

    def test_pure_orgc_returns_connected_clusters(self) -> None:
        graph = nx.path_graph(8)
        result = orgc(graph, 3, alpha=0.5, depth=1)
        self.assertEqual(result.assignment.shape, (8, 3))
        self.assertEqual(result.coarse_adjacency.shape, (3, 3))
        self.assertEqual(len(result.selected_edges), 5)
        self.assertEqual(len(result.clusters), 3)
        for cluster in result.clusters:
            self.assertTrue(nx.is_connected(graph.subgraph(cluster)))

    def test_mix_mode_reaches_target(self) -> None:
        graph = nx.cycle_graph(8)
        graph.add_edge(0, 4)
        result = orgc(graph, 4, depth=1, mix=1.0)
        self.assertEqual(len(result.clusters), 4)
        self.assertEqual(len(result.selected_edges), 4)

    def test_disconnected_components_are_not_forced_together(self) -> None:
        graph = nx.disjoint_union(nx.path_graph(3), nx.path_graph(3))
        with self.assertRaisesRegex(ValueError, "connected components"):
            orgc(graph, 1)

    def test_assignment_matches_labels(self) -> None:
        graph = nx.cycle_graph(6)
        result = orgc(graph, 3)
        dense_assignment = result.assignment.toarray()
        np.testing.assert_allclose(dense_assignment.sum(axis=1), 1.0)
        np.testing.assert_array_equal(dense_assignment.argmax(axis=1), result.labels)

    def test_bound_is_one_minus_total_deficit(self):
        result = orgc(nx.path_graph(3), 2)
        self.assertAlmostEqual(result.forest_lower_bound, 0.5)

    def test_fused_cost_uses_positive_edge_median_and_no_denominator(self):
        # For edge 0--1, a quarter of the mass travels from 0 to 2.
        # Graph distance is 2. Feature distance is 2 / median(1, 3) = 1.
        features = np.array([[0.], [1.], [-2.]])
        out = orgc(nx.path_graph(3), 2, features=features, beta=0.5)
        self.assertEqual(out.feature_scale, 2)
        self.assertAlmostEqual(out.edge_scores[(0, 1)], 1 - 0.25 * 1.5)
        self.assertIsNone(out.forest_lower_bound)

    def test_zero_beta_pools_features_without_changing_partition(self):
        graph = nx.path_graph(["z", "a", "k", "b", "d"])
        X = np.arange(15).reshape(5, 3)
        out = orgc(graph, ratio=0.5, features=X, beta=0)
        self.assertEqual(out.node_order, tuple(graph))
        self.assertEqual(out.clusters, orgc(graph, 3).clusters)
        for c, row in enumerate(out.coarse_features):
            np.testing.assert_allclose(row, X[out.labels == c].mean(axis=0))

    def test_weighted_sparse_adjacency_with_fused_mix(self):
        A = sp.diags([[2, 1, 1, 3], [2, 1, 1, 3]], offsets=[1, -1], shape=(5, 5))
        X = np.ones((5, 2))
        out = orgc(A, 2, mix=1, weighted=True, depth=2, beta=0.5, features=X)
        Q = out.assignment.toarray()
        self.assertEqual(out.feature_scale, 1.0)
        np.testing.assert_allclose(out.coarse_adjacency.toarray(), Q.T @ A @ Q)
        np.testing.assert_allclose(out.coarse_features, 1)
        np.testing.assert_allclose(Q.sum(axis=1), 1)

    def test_seed_does_not_modify_reported_scores(self):
        graph = nx.cycle_graph(9)
        first = orgc(graph, 3, seed=0)
        self.assertEqual(first.edge_scores, orgc(graph, 3).edge_scores)
        self.assertEqual(first.selected_edges, orgc(graph, 3, seed=0).selected_edges)

    def test_identity_budget_and_isolates(self):
        X = np.arange(3)[:, None]
        result = orgc(nx.empty_graph(3), ratio=1, features=X, beta=0.5)
        np.testing.assert_array_equal(result.assignment.toarray(), np.eye(3))
        np.testing.assert_array_equal(result.coarse_features, X)
        self.assertEqual(result.selected_edges, ())

    def test_invalid_inputs(self):
        for kwargs in (dict(), dict(n_coarse=2, ratio=0.5), dict(ratio=0),
                       dict(n_coarse=2, beta=0.1), dict(n_coarse=2, beta=-1),
                       dict(n_coarse=2, features=[[1], [2]]),
                       dict(n_coarse=2, features=[[1], [2], [np.nan]])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                orgc(nx.path_graph(3), **kwargs)


if __name__ == "__main__":
    unittest.main()
