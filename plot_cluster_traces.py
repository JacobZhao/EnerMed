import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt


def load_cluster_data(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    labels = np.array(data["labels"])
    series = np.array(data["Y"])
    return series, labels


def plot_cluster_traces(series, labels, n_clusters, save_path, max_traces=None):
    fig, axes = plt.subplots(n_clusters, 1, figsize=(9, 2.4 * n_clusters), sharex=True, sharey=True)
    if n_clusters == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            ax.set_title(f"Cluster {k} (0 traces)")
            ax.grid(alpha=0.3)
            continue

        if max_traces is not None and len(idx) > max_traces:
            idx = np.random.choice(idx, size=max_traces, replace=False)

        for i in idx:
            ax.plot(series[i], color="teal", alpha=0.12, linewidth=0.8)

        ax.set_title(f"Cluster {k} ({len(idx)} traces)")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", default="./dataset/clustered/Fox_education_load_nor_24h_with_k7.pkl")
    parser.add_argument("--n_clusters", type=int, default=7)
    parser.add_argument("--save_path", default="./dataset/plots/cluster_traces/cluster_traces_k7.png")
    parser.add_argument("--max_traces", type=int, default=None)
    args = parser.parse_args()

    y, labels = load_cluster_data(args.file_path)
    plot_cluster_traces(y, labels, args.n_clusters, args.save_path, args.max_traces)
    print(f"Saved figure: {os.path.abspath(args.save_path)}")
