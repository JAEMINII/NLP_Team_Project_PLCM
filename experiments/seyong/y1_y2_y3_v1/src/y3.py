"""Balanced test t-SNE of the representation selected exclusively on validation."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, trustworthiness
from threadpoolctl import threadpool_limits
from common import RESULTS, SEED, VARIANTS, stable_hash, write_csv, write_json


def run_y3(state, y2):
    docs = state["documents"]
    name = y2["best_representation"]
    vectors = state["representations"][name]
    groups = [np.flatnonzero((docs["split"] == "test") & (docs["variant_type"] == value))
              for value in VARIANTS]
    n_each = min(150, *(len(group) for group in groups))
    if n_each < 1:
        raise ValueError("All five test variants are required for balanced t-SNE")
    chosen = []
    for group in groups:
        indices = sorted(group, key=lambda i: stable_hash(f"{SEED}:{docs.iloc[i]['source_id']}"))
        chosen.extend(indices[:n_each])
    subset = vectors[chosen]
    perplexity = min(30, max(2, (len(chosen) - 1) // 3))
    neighbors = min(10, (len(chosen) - 1) // 2)
    with threadpool_limits(limits=1):
        xy = TSNE(n_components=2, metric="cosine", perplexity=perplexity, init="pca",
                  learning_rate="auto", max_iter=1000, random_state=SEED, n_jobs=1).fit_transform(subset)
        preservation = float(trustworthiness(subset, xy, n_neighbors=neighbors, metric="cosine"))
    points = docs.iloc[chosen][["source_id", "variant_type", "split"]].reset_index(drop=True)
    points["x"], points["y"] = xy[:, 0], xy[:, 1]
    write_csv(RESULTS / "y3_tsne_points.csv", points)
    fig, ax = plt.subplots(figsize=(9.0, 7.0), constrained_layout=True)
    for variant, color, marker in zip(VARIANTS,
            ("#2864A6", "#D77A35", "#3A947C", "#9E66AF", "#C85460"), ("o", "s", "^", "D", "P")):
        part = points[points["variant_type"] == variant]
        ax.scatter(part["x"], part["y"], s=22, alpha=.68, c=color, marker=marker,
                   label=f"{variant} (n={len(part)})", linewidths=0)
    ax.set(title=f"Y3 | {name} | test {len(chosen)} articles\n"
                 f"perplexity={perplexity}, trustworthiness@{neighbors}={preservation:.3f}",
           xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend(frameon=False, ncols=2)
    ax.grid(alpha=.15)
    fig.savefig(RESULTS / "y3_tsne.png", dpi=180)
    plt.close(fig)
    result = {"representation": name, "n": len(chosen), "per_variant": n_each,
              "perplexity": perplexity, "metric": "cosine", "init": "pca", "seed": SEED,
              "trustworthiness_neighbors": neighbors, "trustworthiness": preservation,
              "interpretation": "Neighborhood preservation only; not classification performance or a selection criterion",
              "figure": "results/y3_tsne.png"}
    write_json(RESULTS / "y3_summary.json", result)
    return result
