import numpy as np


class CandidateGenerator:
    def __init__(self, n_patterns, total_size=500, min_weight=0.0, seed=42):
        self.n_patterns = n_patterns
        self.total_size = total_size
        self.min_weight = min_weight
        self.seed = seed
        self.usage = np.zeros(n_patterns, dtype=int)

    def get_anchor_pattern(self):
        return int(np.argmin(self.usage))

    def _random_weights(
        self,
        anchor,
        anchor_boost=0.6,
        concentration=0.3,
        round_decimals=1,
        max_nonzero=3,
    ):
        rng = np.random.default_rng(self.seed)
        w = rng.dirichlet([concentration] * self.n_patterns)
        w[anchor] += anchor_boost
        w = np.clip(w, self.min_weight, None)
        w = w / w.sum()
        if max_nonzero is not None and max_nonzero < len(w):
            keep_idx = np.argsort(w)[-max_nonzero:]
            mask = np.zeros_like(w, dtype=bool)
            mask[keep_idx] = True
            w = np.where(mask, w, 0.0)
            w = w / w.sum()
        w = np.round(w, round_decimals)
        if w.sum() == 0:
            w[anchor] = 1.0
        else:
            w = w / w.sum()
        return w

    def orthogonal_sampling(self, anchor, k=8, candidates=50, max_nonzero=3):
        rng = np.random.default_rng(self.seed)
        pool = []
        for _ in range(candidates):
            w = self._random_weights(anchor, max_nonzero=max_nonzero)
            pool.append(w)

        selected = [pool[rng.integers(0, len(pool))]]
        while len(selected) < k and len(pool) > 0:
            best_idx = None
            best_score = -1
            for i, w in enumerate(pool):
                sims = [cosine_sim(w, s) for s in selected]
                score = min(sims)
                if score < best_score or best_score == -1:
                    best_score = score
                    best_idx = i
            if best_idx is None:
                break
            selected.append(pool.pop(best_idx))
        return selected

    def update_usage(self, U):
        self.usage += (np.array(U) * self.total_size).astype(int)


def cosine_sim(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
