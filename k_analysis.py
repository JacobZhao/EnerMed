import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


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


def evaluate_k_dtw(data_y, k_min=2, k_max=100, sample_size=1000, random_state=42, max_iter=20):
    TimeSeriesKMeans, cdist_dtw = _try_import_tslearn()
    if TimeSeriesKMeans is None:
        raise ImportError("未检测到 tslearn，无法进行 DTW 聚类。请先安装 tslearn。")

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(data_y), size=min(sample_size, len(data_y)), replace=False)
    sample = data_y[idx]
    sample = z_norm(sample)

    max_k = min(k_max, len(sample) - 1)
    if max_k < k_min:
        raise ValueError("样本量过小，无法评估给定的 k 范围。")

    dist = cdist_dtw(sample, sample)
    scores = []
    for k in range(k_min, max_k + 1):
        model = TimeSeriesKMeans(n_clusters=k, metric="dtw", max_iter=max_iter, random_state=random_state)
        labels = model.fit_predict(sample)
        score = silhouette_score(dist, labels, metric="precomputed")
        scores.append((k, score))
    return scores


def plot_k_curve(k_scores, save_path):
    ks = [k for k, _ in k_scores]
    scores = [s for _, s in k_scores]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, scores, marker="o", color="teal", linewidth=2)
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette (DTW)")
    ax.set_title("DTW KMeans: k vs silhouette score")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_scores_csv(k_scores, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("k,silhouette\n")
        for k, s in k_scores:
            f.write(f"{k},{s:.6f}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/raw/Fox_education_load_nor_24h.pkl")
    parser.add_argument("--k_min", type=int, default=2)
    parser.add_argument("--k_max", type=int, default=100)
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--max_iter", type=int, default=20)
    parser.add_argument("--save_dir", default="./dataset/plots/k_selection")
    args = parser.parse_args()

    with open(args.file_path, "rb") as f:
        data = pickle.load(f)

    data_y = np.array(data["Y"])
    scores = evaluate_k_dtw(
        data_y,
        k_min=args.k_min,
        k_max=args.k_max,
        sample_size=args.sample_size,
        random_state=args.random_state,
        max_iter=args.max_iter,
    )

    best_k, best_score = max(scores, key=lambda x: x[1])
    print(f"Best k by DTW silhouette: k={best_k}, score={best_score:.4f}")

    os.makedirs(args.save_dir, exist_ok=True)
    curve_path = os.path.join(args.save_dir, f'k_silhouette_{args.k_min}-{args.k_max}.png')
    csv_path = os.path.join(args.save_dir, f'k_silhouette_{args.k_min}-{args.k_max}.csv')
    plot_k_curve(scores, curve_path)
    save_scores_csv(scores, csv_path)
    print(f"Saved k curve: {curve_path}")
    print(f"Saved scores: {csv_path}")
