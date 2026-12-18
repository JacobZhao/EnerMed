import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt


def _try_import_tslearn():
    try:
        from tslearn.metrics import cdist_dtw
        return cdist_dtw
    except Exception:
        return None


def load_cluster_data(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    labels = np.array(data["labels"])
    series = np.array(data["Y"])
    centers = np.array(data["cluster_centers"])
    return series, labels, centers


def cluster_similarity_scores(series, labels, centers, metric="dtw"):
    scores = {}
    cdist_dtw = _try_import_tslearn() if metric == "dtw" else None

    for k in range(centers.shape[0]):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            scores[k] = np.inf
            continue
        cluster_series = series[idx]
        center = centers[k]

        if metric == "dtw" and cdist_dtw is not None:
            dists = cdist_dtw(cluster_series, center.reshape(1, -1)).reshape(-1)
        else:
            dists = np.linalg.norm(cluster_series - center, axis=1)
        scores[k] = float(np.mean(dists))
    return scores


def plot_ranked_clusters(series, labels, centers, rank_order, save_path, max_traces=None):
    n_clusters = len(rank_order)
    fig, axes = plt.subplots(n_clusters, 1, figsize=(10, 2.2 * n_clusters), sharex=True, sharey=True)
    if n_clusters == 1:
        axes = [axes]

    for row, k in enumerate(rank_order):
        ax = axes[row]
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            ax.set_title(f"Cluster {k} (0 traces)")
            ax.grid(alpha=0.3)
            continue

        if max_traces is not None and len(idx) > max_traces:
            idx = np.random.choice(idx, size=max_traces, replace=False)

        for i in idx:
            ax.plot(series[i], color="gray", alpha=0.12, linewidth=0.8)
        ax.plot(centers[k], color="crimson", linewidth=2, label="center")
        ax.set_title(f"Rank {row + 1} - Cluster {k} ({len(idx)} traces)")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/clustered/Fox_education_load_nor_24h_with_k100.pkl")
    parser.add_argument("--n_clusters", type=int, default=100)
    parser.add_argument("--save_path", default="./dataset/plots/cluster_traces/cluster_traces_k100_ranked.png")
    parser.add_argument("--max_traces", type=int, default=None)
    parser.add_argument("--metric", choices=["dtw", "euclidean"], default="dtw")
    args = parser.parse_args()

    series, labels, centers = load_cluster_data(args.file_path)
    scores = cluster_similarity_scores(series, labels, centers, metric=args.metric)

    rank_order = sorted(range(args.n_clusters), key=lambda k: scores.get(k, np.inf))
    plot_ranked_clusters(series, labels, centers, rank_order, args.save_path, args.max_traces)
    print(f"Saved figure: {os.path.abspath(args.save_path)}")
