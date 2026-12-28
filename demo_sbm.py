"""Generate one attributed SBM and coarsen it with ORGC and Fused ORGC."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np

from orgc import orgc


def make_sbm(seed=19):
    """Three communities with noisy two-dimensional node features."""
    p = np.full((3, 3), 0.018)
    np.fill_diagonal(p, 0.48)
    for trial in range(seed, seed + 1000):
        graph = nx.stochastic_block_model([12, 12, 12], p.tolist(), seed=trial)
        if nx.is_connected(graph):
            break
    else:
        raise RuntimeError("Could not sample a connected graph.")
    block = np.array([graph.nodes[v]["block"] for v in graph])
    centers = np.array([[-1, 0], [1, 0], [0, 1.5]])
    X = centers[block] + np.random.default_rng(seed).normal(0, 0.35, (len(graph), 2))
    return nx.to_numpy_array(graph), X, block


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--ratio", type=float, default=0.25, help="Fraction of nodes retained")
    budget.add_argument("--target", type=int, help="Exact number of coarse nodes")
    parser.add_argument("--depth", type=int, default=1, help="Maximum non-backtracking walk depth")
    parser.add_argument("--alpha", type=float, default=0.5, help="Walk stopping probability")
    parser.add_argument("--mix", type=float, default=0.0, help="Variance penalty strength")
    parser.add_argument("--beta", type=float, default=0.5, help="Feature weight for Fused ORGC")
    parser.add_argument("--seed", type=int, default=19, help="Graph, features, tie-breaking and layout seed")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs",
                        help="Directory for generated arrays, summary and plot")
    args = parser.parse_args()
    if args.target is not None:
        args.ratio = None

    A, X, block = make_sbm(args.seed)
    params = dict(n_coarse=args.target, ratio=args.ratio, alpha=args.alpha,
                  depth=args.depth, mix=args.mix, seed=args.seed)
    # Neither coarsener receives the planted community labels.
    structural = orgc(A, features=X, beta=0.0, **params)
    fused = orgc(A, features=X, beta=args.beta, **params)

    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "sbm_input.npz", A=A, X=X, block=block)
    summary = dict(params, beta=args.beta, input_nodes=len(A), input_edges=int(A.sum() / 2))
    for name, result in [("orgc", structural), ("fused_orgc", fused)]:
        Q = result.assignment.toarray()
        Ac = result.coarse_adjacency.toarray()
        Xc = result.coarse_features
        np.testing.assert_allclose(Ac, Q.T @ A @ Q)
        np.testing.assert_allclose(Xc, (Q.T @ X) / Q.sum(axis=0)[:, None])
        np.savez_compressed(folder / f"{name}.npz", A_c=Ac, X_c=Xc, Q=Q,
                            labels=result.labels, forest=np.array(result.selected_edges, dtype=int).reshape(-1, 2))
        summary[name] = dict(nodes=len(Ac), edges=int(np.count_nonzero(np.triu(Ac, 1))),
                             clusters=result.clusters)
        print(f"{name:12s}  {len(A)} -> {len(Ac)} nodes    Q {Q.shape}    A_c {Ac.shape}    X_c {Xc.shape}")
    (folder / "sbm_demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    draw(A, block, structural, fused, args, folder / "sbm_demo.png")
    print(f"Saved to {folder.resolve()}")


def draw(A, block, structural, fused, args, path):
    """Show edge weights and cluster sizes without using self-loops in the plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = np.array(["#2563b3", "#008779", "#d66a28"])
    centers = np.array([[-0.64, 0.35], [0.64, 0.35], [0, -0.65]])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.55))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.16, top=0.85, wspace=0.06)
    for ax, title, result in zip(axes, ["Input SBM", "ORGC", "Fused ORGC"], [None, structural, fused]):
        graph = nx.from_numpy_array(A) if result is None else result.coarse_graph.copy()
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        groups = block if result is None else np.array([
            np.bincount(block[list(c)]).argmax() for c in result.clusters
        ])
        pos = {}
        for k, center in enumerate(centers):
            nodes = np.flatnonzero(groups == k)
            local = nx.spring_layout(graph.subgraph(nodes), seed=args.seed + k, scale=0.43)
            pos.update({u: center + xy for u, xy in local.items()})
        sizes = [graph.nodes[u].get("size", 1) for u in graph]
        widths = [0.75 + 0.72 * np.log(w) for _, _, w in graph.edges(data="weight")]
        nx.draw_networkx_edges(graph, pos, ax=ax, width=widths, edge_color="#61758b",
                               alpha=0.36 if result is None else 0.78)
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=palette[groups],
                               node_size=[92 if result is None else 245 + 56*s for s in sizes],
                               edgecolors="white", linewidths=1.2)
        if result is not None:
            nx.draw_networkx_labels(graph, pos, dict(enumerate(sizes)), ax=ax,
                                    font_color="white", font_weight="bold", font_size=9)
        ax.set_title(title, fontsize=14, weight="bold", color="#172e46", pad=14)
        ax.text(0.5, -0.02, f"{len(graph)} nodes  /  {graph.number_of_edges()} edges",
                transform=ax.transAxes, ha="center", color="#455d72", fontsize=10)
        ax.set(xlim=(-1.19, 1.19), ylim=(-1.24, 0.99), aspect="equal")
        ax.axis("off")
    fig.text(0.5, 0.043, "Color: majority community     •     Node label: cluster size     •     "
             "Line width: edge weight     •     Self-loops hidden", ha="center", fontsize=9, color="#52687a")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
