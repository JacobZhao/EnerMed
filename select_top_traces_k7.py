import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt


def _try_import_dtw():
    try:
        from tslearn.metrics import cdist_dtw
        return cdist_dtw
    except Exception:
        return None


def z_norm(series):
    mean = series.mean(axis=-1, keepdims=True)
    std = series.std(axis=-1, keepdims=True) + 1e-8
    return (series - mean) / std


def load_cluster_data(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    series = np.array(data["Y"])
    labels = np.array(data["labels"])
    centers = np.array(data["cluster_centers"])
    return data, series, labels, centers


def pick_top_k_per_cluster(series, labels, centers, per_cluster, metric="dtw"):
    cdist_dtw = _try_import_dtw() if metric == "dtw" else None
    selected_indices = []

    for k in range(centers.shape[0]):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            continue
        cluster_series = series[idx]
        center = centers[k]
        if metric == "dtw" and cdist_dtw is not None:
            dists = cdist_dtw(cluster_series, center.reshape(1, -1)).reshape(-1)
        else:
            dists = np.linalg.norm(cluster_series - center, axis=1)

        top_n = min(per_cluster, len(idx))
        top_idx = idx[np.argsort(dists)[:top_n]]
        selected_indices.append(top_idx)

    if len(selected_indices) == 0:
        return np.array([], dtype=int)
    return np.concatenate(selected_indices)


def plot_selected_traces(series, labels, centers, n_clusters, save_path):
    fig, axes = plt.subplots(n_clusters, 1, figsize=(9, 2.4 * n_clusters), sharex=True, sharey=True)
    if n_clusters == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            ax.set_title(f"Cluster {k} (0 traces)")
            ax.grid(alpha=0.3)
            continue
        for i in idx:
            ax.plot(series[i], color="gray", alpha=0.15, linewidth=0.8)
        ax.plot(centers[k], color="crimson", linewidth=2, label="center")
        ax.set_title(f"Cluster {k} (selected {len(idx)} traces)")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/clustered/Fox_education_load_nor_24h_with_k7.pkl")
    parser.add_argument("--per_cluster", type=int, default=500)
    parser.add_argument("--metric", choices=["dtw", "euclidean"], default="dtw")
    parser.add_argument("--selection_dir", default="./dataset/selections")
    parser.add_argument("--plot_dir", default="./dataset/plots/cluster_traces")
    args = parser.parse_args()

    data, series, labels, centers = load_cluster_data(args.file_path)
    series_norm = z_norm(series)
    selected_idx = pick_top_k_per_cluster(series_norm, labels, centers, args.per_cluster, args.metric)
    selected_mask = np.zeros(len(series), dtype=bool)
    selected_mask[selected_idx] = True

    selected = {
        "X": data["X"][selected_mask],
        "Y": data["Y"][selected_mask],
        "labels": labels[selected_mask],
        "cluster_centers": centers,
        "selected_indices": selected_idx,
    }
    remaining = {
        "X": data["X"][~selected_mask],
        "Y": data["Y"][~selected_mask],
        "labels": labels[~selected_mask],
        "cluster_centers": centers,
        "selected_indices": selected_idx,
    }

    os.makedirs(args.selection_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)
    selected_path = os.path.join(args.selection_dir, "k7_selected_top500.pkl")
    remaining_path = os.path.join(args.selection_dir, "k7_remaining.pkl")
    with open(selected_path, "wb") as f:
        pickle.dump(selected, f)
    with open(remaining_path, "wb") as f:
        pickle.dump(remaining, f)

    fig_path = os.path.join(args.plot_dir, "cluster_traces_k7_selected_top500.png")
    plot_selected_traces(series_norm[selected_mask], labels[selected_mask], centers, centers.shape[0], fig_path)

    print(f"Selected samples: {selected['Y'].shape[0]}")
    print(f"Saved selected: {selected_path}")
    print(f"Saved remaining: {remaining_path}")
    print(f"Saved figure: {fig_path}")
