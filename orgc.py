"""Ollivier-Ricci Graph Coarsening (ORGC).

Reference implementation for "Geometry-Aware Graph Coarsening via
Ollivier-Ricci Curvature" by Dunyao Xue, Cheng Meng, and Wenlin Dai.
See references.bib for the paper and the underlying methods.

Examples
--------
orgc(A, ratio=0.25, depth=1, mix=0)                     # structural
orgc(A, n_coarse=9, depth=2, mix=1)                    # variance penalty
orgc(A, n_coarse=9, features=X, beta=0.5, mix=0)        # Fused ORGC
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import ceil
from numbers import Integral
from typing import Dict, Hashable, Iterable, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import ot
import scipy.sparse as sp
from scipy.spatial.distance import cdist


GraphInput = Union[nx.Graph, np.ndarray, sp.spmatrix]
Edge = Tuple[int, int]


@dataclass(frozen=True)
class DiscreteMeasure:
    """Sparse probability measure supported on graph nodes."""

    support: np.ndarray
    mass: np.ndarray


@dataclass(frozen=True)
class ORGCResult:
    """Rows follow node_order. Column j of assignment describes clusters[j].

    coarse_adjacency and assignment are CSR matrices. The selected_edges and
    edge_scores fields use original node names. Scores exclude tie jitter.
    """

    coarse_graph: nx.Graph
    coarse_adjacency: sp.csr_matrix
    assignment: sp.csr_matrix
    labels: np.ndarray
    clusters: Tuple[Tuple[Hashable, ...], ...]
    selected_edges: Tuple[Tuple[Hashable, Hashable], ...]
    edge_scores: Mapping[Tuple[Hashable, Hashable], float]
    forest_lower_bound: Optional[float]
    node_order: Tuple[Hashable, ...]
    coarse_features: Optional[np.ndarray]
    feature_scale: Optional[float]

    @property
    def edge_curvature(self):
        """Backward-compatible name for the structural edge scores."""
        if self.feature_scale is not None:
            raise AttributeError("Use edge_scores for the unnormalized fused score.")
        return self.edge_scores


def orgc(
    graph: GraphInput,
    n_coarse: Optional[int] = None,
    *,
    ratio: Optional[float] = None,
    alpha: float = 0.5,
    depth: int = 1,
    mix: Union[float, bool] = 0.0,
    features: Optional[np.ndarray] = None,
    beta: float = 0.0,
    seed: Optional[int] = None,
    weighted: bool = False,
    weight: str = "weight",
) -> ORGCResult:
    """Contract to n_coarse nodes, or ceil(ratio * N) if ratio is supplied.

    Rows of features follow list(graph.nodes) or the input adjacency order.
    beta=0 keeps structural edge scores. beta=0.5 reproduces the equal-weight
    fused cost. Features are pooled by cluster mean even when beta=0.
    mix=0 selects a maximum-score forest. mix=1 additionally penalizes
    increases in within-cluster score variance. seed=None gives a stable
    ordering. An integer seed enables the experiment's +/-1e-12 jitter.
    """

    clean_graph, node_order = _coerce_graph(graph, weight)
    node_count = clean_graph.number_of_nodes()
    if node_count == 0:
        raise ValueError("graph must contain at least one node")
    if (ratio is None) == (n_coarse is None):
        raise ValueError("provide exactly one of n_coarse or ratio")
    if ratio is not None:
        if isinstance(ratio, (bool, np.bool_)) or not 0.0 < ratio <= 1.0:
            raise ValueError("ratio must lie in (0, 1]")
        # Avoid ceiling 0.07 * 100 to eight because of binary round-off.
        n_coarse = ceil(Decimal(str(ratio)) * node_count)
    if isinstance(n_coarse, bool) or not isinstance(n_coarse, Integral) or not 1 <= n_coarse <= node_count:
        raise ValueError("n_coarse must lie between 1 and the input node count")
    component_count = nx.number_connected_components(clean_graph)
    if n_coarse < component_count:
        raise ValueError(
            "n_coarse must be at least the number of connected components; "
            "ORGC does not merge disconnected components"
        )
    mix_strength = float(mix)
    if not np.isfinite(mix_strength) or mix_strength < 0:
        raise ValueError("mix must be a nonnegative number or boolean")

    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    if features is None and beta > 0:
        raise ValueError("positive beta requires node features")
    if features is not None:
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[0] != node_count or not features.shape[1]:
            raise ValueError("features must have shape (N, d) with d >= 1")
        if not np.all(np.isfinite(features)):
            raise ValueError("features must be finite")

    measures = _build_measures(clean_graph, alpha, depth, weighted)
    scores, scale = _edge_scores(clean_graph, measures, depth, features, beta)
    ranking = scores
    if seed is not None:
        noise = np.random.default_rng(seed).uniform(-1e-12, 1e-12, len(scores))
        ranking = {e: s + float(z) for (e, s), z in zip(scores.items(), noise)}
    if n_coarse == node_count:
        selected_edges = ()
    elif mix_strength == 0.0:
        selected_edges = _pure_contraction_forest(node_count, ranking, n_coarse)
    else:
        selected_edges = _mixed_contraction_forest(clean_graph, ranking, n_coarse, mix_strength)
    return _assemble_result(
        clean_graph,
        node_order,
        n_coarse,
        selected_edges,
        scores,
        features,
        scale,
    )


def depth_h_markov_measures(
    graph: GraphInput,
    *,
    alpha: float = 0.5,
    depth: int = 1,
    weighted: bool = False,
    weight: str = "weight",
) -> Mapping[Hashable, Mapping[Hashable, float]]:
    """Return the depth-h non-backtracking Markov measure at every node."""

    clean_graph, node_order = _coerce_graph(graph, weight)
    measures = _build_measures(clean_graph, alpha, depth, weighted)
    return {
        node_order[source]: {
            node_order[int(node)]: float(mass)
            for node, mass in zip(measure.support, measure.mass)
        }
        for source, measure in enumerate(measures)
    }


def edge_ollivier_ricci_curvatures(
    graph: GraphInput,
    *,
    alpha: float = 0.5,
    depth: int = 1,
    weighted: bool = False,
    weight: str = "weight",
) -> Mapping[Tuple[Hashable, Hashable], float]:
    """Compute depth-h Ollivier-Ricci curvature for every input edge."""

    clean_graph, node_order = _coerce_graph(graph, weight)
    measures = _build_measures(clean_graph, alpha, depth, weighted)
    curvatures, _ = _edge_scores(clean_graph, measures, depth)
    return {
        (node_order[first], node_order[second]): value
        for (first, second), value in curvatures.items()
    }


# Graph representation and contraction statistics

class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[item] != item:
            parent = int(self.parent[item])
            self.parent[item] = root
            item = parent
        return root

    def union(self, first: int, second: int) -> bool:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return False
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1
        return True


@dataclass
class _CurvatureStats:
    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    max_curvature: float = -np.inf
    max_edge: Optional[Edge] = None

    def add(self, curvature: float, edge: Edge) -> None:
        self.count += 1
        self.total += curvature
        self.total_sq += curvature * curvature
        candidate = tuple(sorted(edge))
        if (
            curvature > self.max_curvature
            or (
                curvature == self.max_curvature
                and (self.max_edge is None or candidate < self.max_edge)
            )
        ):
            self.max_curvature = curvature
            self.max_edge = candidate

    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        mean = self.total / self.count
        return max(self.total_sq / self.count - mean * mean, 0.0)

    @classmethod
    def combine(cls, *items: Optional["_CurvatureStats"]) -> "_CurvatureStats":
        result = cls()
        for item in items:
            if item is None:
                continue
            result.count += item.count
            result.total += item.total
            result.total_sq += item.total_sq
            if item.max_edge is None:
                continue
            if (
                item.max_curvature > result.max_curvature
                or (
                    item.max_curvature == result.max_curvature
                    and (result.max_edge is None or item.max_edge < result.max_edge)
                )
            ):
                result.max_curvature = item.max_curvature
                result.max_edge = item.max_edge
        return result


def _pair(first: int, second: int) -> Tuple[int, int]:
    return (first, second) if first < second else (second, first)


def _coerce_graph(graph: GraphInput, weight: str) -> Tuple[nx.Graph, Tuple[Hashable, ...]]:
    if isinstance(graph, nx.Graph):
        if graph.is_directed():
            raise ValueError("ORGC currently requires an undirected graph")
        if graph.is_multigraph():
            raise ValueError("ORGC currently requires a simple graph")
        node_order = tuple(graph.nodes())
        mapping = {node: index for index, node in enumerate(node_order)}
        clean = nx.Graph()
        clean.add_nodes_from(range(len(node_order)))
        for first, second, data in graph.edges(data=True):
            if first == second:
                continue
            edge_weight = float(data.get(weight, 1.0))
            if not np.isfinite(edge_weight) or edge_weight < 0:
                raise ValueError("edge weights must be finite and nonnegative")
            if edge_weight > 0:
                clean.add_edge(mapping[first], mapping[second], weight=edge_weight)
        return clean, node_order

    if sp.issparse(graph):
        adjacency = sp.csr_matrix(graph, dtype=float)
        if adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("adjacency matrix must be square")
        difference = adjacency - adjacency.T
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-10:
            raise ValueError("adjacency matrix must be symmetric")
        adjacency = adjacency.copy()
        adjacency.setdiag(0.0)
        adjacency.eliminate_zeros()
        if adjacency.nnz and (
            np.any(~np.isfinite(adjacency.data)) or np.any(adjacency.data < 0)
        ):
            raise ValueError("edge weights must be finite and nonnegative")
        if hasattr(nx, "from_scipy_sparse_array"):
            clean = nx.from_scipy_sparse_array(adjacency, edge_attribute="weight")
        else:
            clean = nx.from_scipy_sparse_matrix(adjacency, edge_attribute="weight")
        return clean, tuple(range(adjacency.shape[0]))

    adjacency = np.asarray(graph, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency matrix must be square")
    if not np.allclose(adjacency, adjacency.T, rtol=0, atol=1e-10):
        raise ValueError("adjacency matrix must be symmetric")
    if np.any(~np.isfinite(adjacency)) or np.any(adjacency < 0):
        raise ValueError("edge weights must be finite and nonnegative")
    adjacency = adjacency.copy()
    np.fill_diagonal(adjacency, 0.0)
    clean = nx.from_numpy_array(adjacency)
    return clean, tuple(range(adjacency.shape[0]))


# Depth-h Markov neighborhoods and exact local transport

def _transition_probabilities(
    graph: nx.Graph,
    current: int,
    previous: Optional[int],
    weighted: bool,
) -> Sequence[Tuple[int, float]]:
    candidates = sorted(node for node in graph.neighbors(current) if node != previous)
    if not candidates:
        return ()
    if not weighted:
        probability = 1.0 / len(candidates)
        return tuple((node, probability) for node in candidates)
    affinities = np.asarray(
        [float(graph[current][node].get("weight", 1.0)) for node in candidates],
        dtype=float,
    )
    total = float(affinities.sum())
    if total <= 0:
        probability = 1.0 / len(candidates)
        return tuple((node, probability) for node in candidates)
    probabilities = affinities / total
    return tuple((node, float(value)) for node, value in zip(candidates, probabilities))


def _advance_nonbacktracking(
    graph: nx.Graph,
    states: Mapping[Tuple[int, int], float],
    weighted: bool,
) -> Dict[Tuple[int, int], float]:
    next_states: Dict[Tuple[int, int], float] = {}
    for (previous, current), state_mass in states.items():
        if previous == current:
            next_states[(current, current)] = (
                next_states.get((current, current), 0.0) + state_mass
            )
            continue
        transitions = _transition_probabilities(graph, current, previous, weighted)
        if not transitions:
            next_states[(current, current)] = (
                next_states.get((current, current), 0.0) + state_mass
            )
            continue
        for next_node, probability in transitions:
            state = (current, next_node)
            next_states[state] = next_states.get(state, 0.0) + state_mass * probability
    return next_states


def _measure_from_accumulator(accumulator: Mapping[int, float]) -> DiscreteMeasure:
    support = np.asarray(sorted(accumulator), dtype=np.int64)
    mass = np.asarray([accumulator[node] for node in support], dtype=float)
    mass[np.abs(mass) < 1e-15] = 0.0
    positive = mass > 0
    support = support[positive]
    mass = mass[positive]
    mass /= mass.sum()
    return DiscreteMeasure(support=support, mass=mass)


def _build_measures(
    graph: nx.Graph,
    alpha: float,
    depth: int,
    weighted: bool,
) -> Tuple[DiscreteMeasure, ...]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if isinstance(depth, bool) or not isinstance(depth, Integral) or depth < 1:
        raise ValueError("depth must be a positive integer")

    measures = []
    for source in range(graph.number_of_nodes()):
        if graph.degree(source) == 0 or alpha == 1.0:
            measures.append(
                DiscreteMeasure(
                    support=np.asarray([source], dtype=np.int64),
                    mass=np.asarray([1.0], dtype=float),
                )
            )
            continue

        accumulator: Dict[int, float] = {source: alpha}
        states: Dict[Tuple[int, int], float] = {}
        for neighbor, probability in _transition_probabilities(
            graph, source, previous=None, weighted=weighted
        ):
            states[(source, neighbor)] = probability

        surviving_mass = 1.0 - alpha
        for step in range(1, depth + 1):
            coefficient = surviving_mass if step == depth else alpha * surviving_mass
            for (_, endpoint), probability in states.items():
                accumulator[endpoint] = (
                    accumulator.get(endpoint, 0.0) + coefficient * probability
                )
            if step < depth:
                surviving_mass *= 1.0 - alpha
                states = _advance_nonbacktracking(graph, states, weighted)

        measures.append(_measure_from_accumulator(accumulator))
    return tuple(measures)


class _HopDistanceCache:
    def __init__(self, graph: nx.Graph, cutoff: int) -> None:
        self.graph = graph
        self.cutoff = cutoff
        self.rows: Dict[int, Mapping[int, int]] = {}

    def matrix(self, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
        cost = np.empty((len(sources), len(targets)), dtype=float)
        for row_index, source in enumerate(sources):
            source_int = int(source)
            if source_int not in self.rows:
                self.rows[source_int] = nx.single_source_shortest_path_length(
                    self.graph, source_int, cutoff=self.cutoff
                )
            distances = self.rows[source_int]
            for column_index, target in enumerate(targets):
                target_int = int(target)
                if target_int not in distances:
                    raise RuntimeError(
                        "local transport supports are unexpectedly disconnected"
                    )
                cost[row_index, column_index] = float(distances[target_int])
        return cost


def _edge_scores(
    graph: nx.Graph,
    measures: Sequence[DiscreteMeasure],
    depth: int,
    features: Optional[np.ndarray] = None,
    beta: float = 0.0,
) -> Tuple[Dict[Edge, float], Optional[float]]:
    """Solve each transport problem only on the two local supports."""
    edges = sorted(_pair(u, v) for u, v in graph.edges())
    scale = None
    if beta > 0:
        # D.2 normalizes feature distances by the positive edge median.
        lengths = np.array([np.linalg.norm(features[u] - features[v]) for u, v in edges])
        positive = lengths[lengths > 0]
        scale = float(np.median(positive)) if positive.size else 1.0
    # For adjacent centers, any support pair is at most 2h+1 hops apart.
    distance_cache = _HopDistanceCache(graph, cutoff=2 * depth + 1)
    scores: Dict[Edge, float] = {}
    for first, second in edges:
        first_measure = measures[first]
        second_measure = measures[second]
        ground_cost = distance_cache.matrix(
            first_measure.support, second_measure.support
        )
        if scale is not None:
            dx = cdist(features[first_measure.support], features[second_measure.support])
            ground_cost = (1.0 - beta) * ground_cost + beta * (dx / scale)
        wasserstein = float(
            ot.emd2(first_measure.mass, second_measure.mass, ground_cost)
        )
        # The ENZYMES experiment uses 1 - W directly, with no further division.
        scores[(first, second)] = 1.0 - wasserstein
    return scores, scale


# Forest selection and quotient graph

def _pure_contraction_forest(
    node_count: int,
    curvatures: Mapping[Edge, float],
    target_size: int,
) -> Tuple[Edge, ...]:
    disjoint_set = _DisjointSet(node_count)
    selected = []
    required = node_count - target_size
    ordered_edges = sorted(
        curvatures,
        key=lambda edge: (-curvatures[edge], edge[0], edge[1]),
    )
    for first, second in ordered_edges:
        if disjoint_set.union(first, second):
            selected.append((first, second))
            if len(selected) == required:
                break
    if len(selected) != required:
        raise RuntimeError("the graph does not contain a feasible contraction forest")
    return tuple(selected)


def _minmax(values: np.ndarray) -> np.ndarray:
    spread = float(np.ptp(values))
    if spread <= 1e-15:
        return np.ones_like(values, dtype=float)
    return (values - float(values.min())) / spread


def _mixed_contraction_forest(
    graph: nx.Graph,
    curvatures: Mapping[Edge, float],
    target_size: int,
    mix_strength: float,
) -> Tuple[Edge, ...]:
    node_count = graph.number_of_nodes()
    active = range(node_count)
    internal = {node: _CurvatureStats() for node in active}
    neighbors = {node: set() for node in active}
    bridges: Dict[Tuple[int, int], _CurvatureStats] = {}

    for edge, curvature in curvatures.items():
        first, second = edge
        pair = _pair(first, second)
        stats = bridges.setdefault(pair, _CurvatureStats())
        stats.add(curvature, edge)
        neighbors[first].add(second)
        neighbors[second].add(first)

    selected = []
    for _ in range(node_count - target_size):
        if not bridges:
            raise RuntimeError("the graph does not contain a feasible contraction forest")

        candidates = sorted(bridges.items())
        candidate_curvatures = np.asarray(
            [stats.max_curvature for _, stats in candidates], dtype=float
        )
        variance_gains = []
        for (first, second), bridge_stats in candidates:
            merged = _CurvatureStats.combine(
                internal[first], internal[second], bridge_stats
            )
            first_count = internal[first].count
            second_count = internal[second].count
            if first_count + second_count:
                baseline = (
                    first_count * internal[first].variance()
                    + second_count * internal[second].variance()
                ) / (first_count + second_count)
            else:
                baseline = 0.0
            variance_gains.append(merged.variance() - baseline)

        normalized_curvature = _minmax(candidate_curvatures)
        normalized_gain = _minmax(np.asarray(variance_gains, dtype=float))
        scores = normalized_curvature / (1.0 + mix_strength * normalized_gain)
        best_index = max(
            range(len(candidates)),
            key=lambda index: (
                float(scores[index]),
                float(candidate_curvatures[index]),
                -candidates[index][0][0],
                -candidates[index][0][1],
            ),
        )
        (first, second), connecting_stats = candidates[best_index]
        if connecting_stats.max_edge is None:
            raise RuntimeError("missing bridge edge for a mixed contraction")
        selected.append(connecting_stats.max_edge)

        keep, drop = _pair(first, second)
        internal[keep] = _CurvatureStats.combine(
            internal[keep], internal[drop], connecting_stats
        )
        bridges.pop((keep, drop), None)

        merged_neighbors = (neighbors[keep] | neighbors[drop]) - {keep, drop}
        new_neighbors = set()
        for other in sorted(merged_neighbors):
            keep_stats = bridges.pop(_pair(keep, other), None)
            drop_stats = bridges.pop(_pair(drop, other), None)
            combined = _CurvatureStats.combine(keep_stats, drop_stats)
            neighbors[other].discard(keep)
            neighbors[other].discard(drop)
            if combined.count:
                bridges[_pair(keep, other)] = combined
                neighbors[other].add(keep)
                new_neighbors.add(other)

        neighbors[keep] = new_neighbors
        del neighbors[drop]
        del internal[drop]

    return tuple(selected)


def _cluster_labels_from_forest(
    node_count: int,
    selected_edges: Iterable[Edge],
) -> Tuple[np.ndarray, Tuple[Tuple[int, ...], ...]]:
    disjoint_set = _DisjointSet(node_count)
    for first, second in selected_edges:
        disjoint_set.union(first, second)
    grouped: Dict[int, list[int]] = {}
    for node in range(node_count):
        grouped.setdefault(disjoint_set.find(node), []).append(node)
    components = tuple(
        tuple(nodes) for _, nodes in sorted(grouped.items(), key=lambda item: min(item[1]))
    )
    labels = np.empty(node_count, dtype=np.int64)
    for cluster_index, nodes in enumerate(components):
        labels[list(nodes)] = cluster_index
    return labels, components


def _adjacency(graph: nx.Graph) -> sp.csr_matrix:
    nodes = list(range(graph.number_of_nodes()))
    if hasattr(nx, "to_scipy_sparse_array"):
        matrix = nx.to_scipy_sparse_array(
            graph, nodelist=nodes, weight="weight", format="csr", dtype=float
        )
        return sp.csr_matrix(matrix)
    return nx.to_scipy_sparse_matrix(
        graph, nodelist=nodes, weight="weight", format="csr", dtype=float
    )


def _assemble_result(
    graph: nx.Graph,
    node_order: Tuple[Hashable, ...],
    target_size: int,
    selected_edges: Sequence[Edge],
    scores: Mapping[Edge, float],
    features: Optional[np.ndarray],
    feature_scale: Optional[float],
) -> ORGCResult:
    node_count = graph.number_of_nodes()
    labels, integer_clusters = _cluster_labels_from_forest(node_count, selected_edges)
    rows = np.arange(node_count, dtype=np.int64)
    assignment = sp.csr_matrix(
        (np.ones(node_count, dtype=float), (rows, labels)),
        shape=(node_count, target_size),
    )
    adjacency = _adjacency(graph)
    coarse_adjacency = sp.csr_matrix(assignment.T @ adjacency @ assignment)
    coarse_features = None
    if features is not None:
        coarse_features = (assignment.T @ features) / np.bincount(labels)[:, None]
    if hasattr(nx, "from_scipy_sparse_array"):
        coarse_graph = nx.from_scipy_sparse_array(
            coarse_adjacency, edge_attribute="weight"
        )
    else:
        coarse_graph = nx.from_scipy_sparse_matrix(
            coarse_adjacency, edge_attribute="weight"
        )

    clusters = tuple(
        tuple(node_order[node] for node in cluster) for cluster in integer_clusters
    )
    for cluster_index, members in enumerate(clusters):
        coarse_graph.nodes[cluster_index]["members"] = members
        coarse_graph.nodes[cluster_index]["size"] = len(members)

    original_selected = tuple(
        (node_order[first], node_order[second]) for first, second in selected_edges
    )
    original_scores = {
        (node_order[first], node_order[second]): value
        for (first, second), value in scores.items()
    }
    # Proposition 1 applies to the structural objective with nontrivial clusters.
    lower_bound = None
    if feature_scale is None and selected_edges:
        lower_bound = 1.0 - sum(1.0 - scores[_pair(u, v)] for u, v in selected_edges)
    return ORGCResult(
        coarse_graph=coarse_graph,
        coarse_adjacency=coarse_adjacency,
        assignment=assignment,
        labels=labels,
        clusters=clusters,
        selected_edges=original_selected,
        edge_scores=original_scores,
        forest_lower_bound=lower_bound,
        node_order=node_order,
        coarse_features=coarse_features,
        feature_scale=feature_scale,
    )


__all__ = [
    "DiscreteMeasure",
    "ORGCResult",
    "depth_h_markov_measures",
    "edge_ollivier_ricci_curvatures",
    "orgc",
]
