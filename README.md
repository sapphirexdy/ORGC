# ORGC · Geometry-Aware Graph Coarsening via Ollivier-Ricci Curvature

**Dunyao Xue, Cheng Meng, Wenlin Dai**  
Institute of Statistics and Big Data, Renmin University of China  
International Conference on Learning Representations (ICLR), 2027

[Paper](https://sapphirexdy.github.io/assets/pdf/orgc-iclr-2027.pdf) · [OpenReview](https://openreview.net/forum?id=FpBiPA2CsW) · [Implementation](orgc.py) · [Demo](demo_sbm.py) · [Citation](#citation)

Ollivier-Ricci Graph Coarsening (ORGC) compresses a graph by merging adjacent nodes with similar local neighborhoods. It computes curvature on the original graph, selects a forest of high-curvature edges, and contracts each tree into a single node. **Fused ORGC** also uses node features to decide which edges to contract.

![ORGC selects a contraction forest on the original graph and reduces three communities to three coarse nodes.](assets/orgc_method.png)

*Figure 1(b) from the paper. Numbers indicate the order of contractions. Blue edges connect the resulting clusters.*

## Quick start

Run the following commands from the repository root with Python 3.9 or later. The demo runs on CPU and generates its own input.

```bash
python -m pip install -r requirements.txt
python demo_sbm.py
```

The demo samples a connected stochastic block model [4] with three communities of 12 nodes each and two noisy features per node. Both methods compress the same **36 nodes to 9**. The planted community labels are used to generate features and color the plot. Neither method receives the labels.

![Synthetic input graph alongside the ORGC and Fused ORGC outputs at 25% retention.](assets/sbm_demo.png)

*The numbers inside coarse nodes give cluster sizes. Edge width shows total weight between clusters. The plot omits self-loops.*

Each run writes the input graph, both coarsening results, cluster memberships, and a comparison plot to `outputs/`. To retain six nodes and enable the variance penalty, run

```bash
python demo_sbm.py --target 6 --depth 2 --mix 1 --beta 0.5 --seed 12 --output-dir outputs/mix1
```

## Python API

The example below runs independently of the command-line demo. Replace `make_sbm` with your own adjacency matrix `A` and optional node features `X` to use another graph.

```python
from demo_sbm import make_sbm
from orgc import orgc

A, X, _ = make_sbm(seed=19)

structural = orgc(A, ratio=0.25, depth=1, mix=0, seed=19)
mixed = orgc(A, n_coarse=9, depth=2, mix=1, seed=19)
fused = orgc(A, n_coarse=9, features=X, beta=0.5, seed=19)

Q = fused.assignment
A_c = fused.coarse_adjacency
X_c = fused.coarse_features
print(Q.shape, A_c.shape, X_c.shape)  # (36, 9) (9, 9) (9, 2)
print(fused.clusters)
```

`Q` assigns each input node to one cluster. The coarse adjacency `A_c = Q.T @ A @ Q` retains internal edge weight on the diagonal. Each row of `X_c` is the mean feature vector of one cluster. The result also exposes `node_order`, `labels`, `edge_scores`, and `selected_edges`.

### Parameters

| Argument | Description |
|---|---|
| `graph` | Undirected NetworkX graph, NumPy adjacency matrix, or SciPy sparse matrix. Input self-loops are ignored. |
| `n_coarse` or `ratio` | Specify one target count or retention fraction. A ratio retains `ceil(ratio * N)` nodes. Each connected component needs at least one coarse node. |
| `alpha=0.5` | Stopping probability of the local walk. |
| `depth=1` | Maximum non-backtracking walk depth. The paper evaluates depths 1 and 2. |
| `mix=0` | Use fixed edge scores. Set `mix=1` to penalize increases in within-cluster edge-score variance. |
| `features=None` | Dense `(N, d)` array in adjacency order or `list(graph.nodes)` order. Supplied features are pooled even when `beta=0`. |
| `beta=0` | Feature contribution to the transport cost, from 0 to 1. Set `beta=0.5` for equal structural and feature weights. |
| `seed=None` | Use a stable edge order. An integer enables reproducible score perturbations of at most `1e-12` for tie-breaking. |
| `weighted=False`, `weight="weight"` | Enable edge-weighted walk transitions. Graph distances count hops. The coarse graph retains input edge weights. |

### Edge scoring and contraction

**ORGC.** For each input edge, the implementation computes the Wasserstein distance between endpoint neighborhoods [1] with the exact transport solver in POT [3]. With `mix=0`, a descending Kruskal pass [2] skips cycles and stops at the requested node count. For unperturbed structural scores this maximizes the paper's forest lower bound on RGC.

**Fused ORGC.** The attribute experiment in Appendix D.2 uses the score `1 - W1` with transport cost `(1 - beta) * hops + beta * feature_distance`. Euclidean feature distances are divided by the median positive feature distance over input edges, with a fallback scale of 1.

**Variance penalty.** The `mix` and `beta` parameters are independent. With `mix > 0`, each step rescales the maximum edge score between clusters and the change in internal score variance to [0, 1]. The merge priority is `score / (1 + mix * variance_gain)`. This option rescans candidate merges after each contraction.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use ORGC in your research, please cite our paper.

```bibtex
@inproceedings{xue2027orgc,
  title     = {Geometry-Aware Graph Coarsening via {Ollivier-Ricci} Curvature},
  author    = {Xue, Dunyao and Meng, Cheng and Dai, Wenlin},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=FpBiPA2CsW}
}
```

## References

1. Yann Ollivier. [Ricci curvature of Markov chains on metric spaces](https://doi.org/10.1016/j.jfa.2008.11.001). *Journal of Functional Analysis*, 256(3), 810–864, 2009.
2. Joseph B. Kruskal, Jr. [On the shortest spanning subtree of a graph and the traveling salesman problem](https://doi.org/10.1090/S0002-9939-1956-0078686-7). *Proceedings of the American Mathematical Society*, 7(1), 48–50, 1956.
3. Rémi Flamary et al. [POT: Python Optimal Transport](https://jmlr.org/papers/v22/20-451.html). *Journal of Machine Learning Research*, 22(78), 1–8, 2021.
4. Paul W. Holland, Kathryn Blackmond Laskey, and Samuel Leinhardt. [Stochastic blockmodels: First steps](https://doi.org/10.1016/0378-8733%2883%2990021-7). *Social Networks*, 5(2), 109–137, 1983.

[BibTeX references](references.bib) · [Citation metadata](CITATION.cff) · [MIT license](LICENSE)
