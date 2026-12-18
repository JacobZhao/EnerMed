import numpy as np
import pickle


def load_clustered_selection(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    x = data["X"]
    y = data["Y"]
    labels = np.array(data["labels"])
    return x, y, labels


def build_cluster_index(labels):
    clusters = {}
    for idx, c in enumerate(labels):
        clusters.setdefault(int(c), []).append(idx)
    return clusters


def sample_prescription_indices(cluster_index, weights, total_size, seed=42, round_decimals=1):
    rng = np.random.default_rng(seed)
    indices = []
    weights = np.array(weights, dtype=float)
    if weights.sum() <= 0:
        raise ValueError("处方权重总和必须大于 0。")
    weights = np.round(weights, round_decimals)
    if weights.sum() == 0:
        weights = np.array(weights, dtype=float)
        weights[np.argmax(weights)] = 1.0
    weights = weights / weights.sum()
    per_cluster = (weights * total_size).astype(int)
    remainder = total_size - per_cluster.sum()

    for i in range(remainder):
        per_cluster[i % len(per_cluster)] += 1

    for c, count in enumerate(per_cluster):
        pool = cluster_index.get(c, [])
        if len(pool) == 0:
            continue
        pick = rng.choice(pool, size=min(count, len(pool)), replace=False)
        indices.extend(pick.tolist())
    return indices
