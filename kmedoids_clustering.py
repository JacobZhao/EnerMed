import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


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


def kmedoids_precomputed(dist, k, random_state=42, max_iter=50):
    rng = np.random.default_rng(random_state)
    n = dist.shape[0]
    if k >= n:
        raise ValueError("k 必须小于样本数。")
    medoids = rng.choice(n, size=k, replace=False)
    labels = np.argmin(dist[:, medoids], axis=1)

    for _ in range(max_iter):
        old_medoids = medoids.copy()
        for cluster_id in range(k):
            idx = np.where(labels == cluster_id)[0]
            if len(idx) == 0:
                continue
            cluster_dist = dist[np.ix_(idx, idx)]
            new_medoid_local = np.argmin(cluster_dist.sum(axis=1))
            medoids[cluster_id] = idx[new_medoid_local]

        labels = np.argmin(dist[:, medoids], axis=1)
        if np.array_equal(old_medoids, medoids):
            break
    return labels, medoids


def evaluate_k_dtw_kmedoids(data_y, k_min, k_max, sample_size, random_state, max_iter):
    cdist_dtw = _try_import_dtw()
    if cdist_dtw is None:
        raise ImportError("未检测到 tslearn，无法计算 DTW 距离。请先安装 tslearn。")

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(data_y), size=min(sample_size, len(data_y)), replace=False)
    sample = z_norm(data_y[idx])

    max_k = min(k_max, len(sample) - 1)
    if max_k < k_min:
        raise ValueError("样本量过小，无法评估给定的 k 范围。")

    dist = cdist_dtw(sample, sample)
    scores = []
    for k in range(k_min, max_k + 1):
        labels, _ = kmedoids_precomputed(dist, k, random_state=random_state, max_iter=max_iter)
        score = silhouette_score(dist, labels, metric="precomputed")
        scores.append((k, score))
    return scores


def assign_labels_by_dtw(series, centers):
    cdist_dtw = _try_import_dtw()
    if cdist_dtw is None:
        raise ImportError("未检测到 tslearn，无法进行 DTW 距离计算。请先安装 tslearn。")
    dist = cdist_dtw(series, centers)
    return np.argmin(dist, axis=1)


def fit_kmedoids(data_y, k, random_state, max_iter, fit_sample_size=None):
    cdist_dtw = _try_import_dtw()
    if cdist_dtw is None:
        raise ImportError("未检测到 tslearn，无法计算 DTW 距离。请先安装 tslearn。")

    if fit_sample_size is None or fit_sample_size >= len(data_y):
        dist = cdist_dtw(data_y, data_y)
        labels, medoid_indices = kmedoids_precomputed(dist, k, random_state=random_state, max_iter=max_iter)
        centers = data_y[medoid_indices]
        return None, labels, centers, medoid_indices

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(data_y), size=fit_sample_size, replace=False)
    sample = data_y[idx]
    dist = cdist_dtw(sample, sample)
    labels_sample, medoid_indices = kmedoids_precomputed(dist, k, random_state=random_state, max_iter=max_iter)
    centers = sample[medoid_indices]
    labels = assign_labels_by_dtw(data_y, centers)
    return None, labels, centers, medoid_indices


def plot_k_curve(k_scores, save_path):
    ks = [k for k, _ in k_scores]
    scores = [s for _, s in k_scores]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, scores, marker="o", color="teal", linewidth=2)
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette (DTW)")
    ax.set_title("DTW K-Medoids: k vs silhouette score")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cluster_centers(centers, save_path):
    n_clusters = centers.shape[0]
    fig, axes = plt.subplots(n_clusters, 1, figsize=(8, 2.2 * n_clusters), sharex=True)
    if n_clusters == 1:
        axes = [axes]
    for k, ax in enumerate(axes):
        ax.plot(centers[k], color="crimson", linewidth=2, label="medoid")
        ax.set_title(f"Cluster {k} medoid")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/raw/Fox_education_load_nor_24h.pkl")
    parser.add_argument("--k_min", type=int, default=2)
    parser.add_argument("--k_max", type=int, default=30)
    parser.add_argument("--eval_sample_size", type=int, default=500)
    parser.add_argument("--fit_sample_size", type=int, default=None)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--save_dir", default="./dataset/clustered")
    parser.add_argument("--plot_dir", default="./dataset/plots/cluster_centers")
    parser.add_argument("--curve_dir", default="./dataset/plots/k_selection")
    args = parser.parse_args()

    with open(args.file_path, "rb") as f:
        data = pickle.load(f)

    data_y = np.array(data["Y"])
    data_y = z_norm(data_y)

    scores = evaluate_k_dtw_kmedoids(
        data_y,
        k_min=args.k_min,
        k_max=args.k_max,
        sample_size=args.eval_sample_size,
        random_state=args.random_state,
        max_iter=args.max_iter,
    )
    best_k, best_score = max(scores, key=lambda x: x[1])
    print(f"Best k by DTW silhouette: k={best_k}, score={best_score:.4f}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)
    os.makedirs(args.curve_dir, exist_ok=True)
    curve_path = os.path.join(args.curve_dir, f'kmedoids_k_silhouette_{args.k_min}-{args.k_max}.png')
    plot_k_curve(scores, curve_path)
    print(f"Saved k curve: {curve_path}")

    model, labels, centers, medoid_indices = fit_kmedoids(
        data_y,
        k=best_k,
        random_state=args.random_state,
        max_iter=args.max_iter,
        fit_sample_size=args.fit_sample_size,
    )

    data_dict = {
        "X": data["X"],
        "Y": data["Y"],
        "labels": labels,
        "cluster_centers": centers,
        "medoid_indices": medoid_indices,
    }
    save_path = os.path.join(args.save_dir, f'Fox_education_load_nor_24h_kmedoids_k{best_k}.pkl')
    with open(save_path, "wb") as f:
        pickle.dump(data_dict, f)

    centers_path = os.path.join(args.plot_dir, f'kmedoids_centers_k{best_k}.png')
    plot_cluster_centers(centers, centers_path)
    print(f"Saved dataset: {save_path}")
    print(f"Saved centers figure: {centers_path}")
