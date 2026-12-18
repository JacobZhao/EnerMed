import argparse
import os
import pickle
import joblib
import numpy as np
import matplotlib.pyplot as plt


def _try_import_tslearn():
    try:
        from tslearn.clustering import TimeSeriesKMeans
        from tslearn.metrics import cdist_dtw
        return TimeSeriesKMeans, cdist_dtw
    except Exception:
        return None, None


def z_norm(series):
    mean = series.mean(axis=-1, keepdims=True)
    std = series.std(axis=-1, keepdims=True) + 1e-8
    return (series - mean) / std


def fit_final_model(data_y, k, random_state=42, max_iter=50):
    TimeSeriesKMeans, _ = _try_import_tslearn()
    if TimeSeriesKMeans is None:
        raise ImportError("未检测到 tslearn，无法进行 DTW 聚类。请先安装 tslearn。")
    model = TimeSeriesKMeans(n_clusters=k, metric="dtw", max_iter=max_iter, random_state=random_state)
    labels = model.fit_predict(data_y)
    return model, labels


def find_representative_traces(data_y, labels, centers, top_n=1):
    reps = []
    for k in range(centers.shape[0]):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            reps.append([])
            continue
        cluster_series = data_y[idx]
        dists = np.linalg.norm(cluster_series - centers[k], axis=1)
        sorted_idx = idx[np.argsort(dists)[:top_n]]
        reps.append(sorted_idx.tolist())
    return reps


def plot_cluster_centers(data_y, labels, centers, reps, save_path):
    n_clusters = centers.shape[0]
    fig, axes = plt.subplots(n_clusters, 1, figsize=(8, 2.2 * n_clusters), sharex=True)
    if n_clusters == 1:
        axes = [axes]
    for k, ax in enumerate(axes):
        ax.plot(centers[k], color="teal", linewidth=2, label="center")
        for idx in reps[k]:
            ax.plot(data_y[idx], color="gray", alpha=0.4, linewidth=1)
        ax.set_title(f"Cluster {k} center + representative traces")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/raw/Fox_education_load_nor_24h.pkl")
    parser.add_argument("--output_dir", default="./dataset/clustered")
    parser.add_argument("--model_dir", default="./dataset/models")
    parser.add_argument("--plot_dir", default="./dataset/plots/cluster_centers")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--top_n", type=int, default=1)
    args = parser.parse_args()

    with open(args.file_path, 'rb') as file:
        data = pickle.load(file)

    data_y = np.array(data['Y'])
    data_y = z_norm(data_y)

    model, labels = fit_final_model(data_y, args.k, args.random_state, args.max_iter)
    centers = model.cluster_centers_.squeeze()
    reps = find_representative_traces(data_y, labels, centers, top_n=args.top_n)

    data_dict = {
        'X': data['X'],
        'Y': data['Y'],
        'labels': labels,
        'cluster_centers': centers
    }

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)

    save_path = os.path.join(args.output_dir, f'Fox_education_load_nor_24h_with_k{args.k}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(data_dict, f)

    joblib.dump(model, os.path.join(args.model_dir, f'dtw_kmeans_k{args.k}.workflow'))

    fig_path = os.path.join(args.plot_dir, f'cluster_centers_k{args.k}.png')
    plot_cluster_centers(data_y, labels, centers, reps, fig_path)
    print(f"Saved dataset: {save_path}")
    print(f"Saved model: {os.path.join(args.folder, f'dtw_kmeans_k{args.k}.workflow')}")
    print(f"Saved figure: {fig_path}")