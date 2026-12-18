import numpy as np


def search_best_prescription(knowledge, samples=200, seed=42):
    rng = np.random.default_rng(seed)
    best_u = None
    best_score = -1e9
    n = knowledge.n_patterns
    for _ in range(samples):
        w = rng.random(n)
        w = w / w.sum()
        score = knowledge.compute_utility(w, np.diag(knowledge.A))
        if score > best_score:
            best_score = score
            best_u = w
    return best_u, best_score
