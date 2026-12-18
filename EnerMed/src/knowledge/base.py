import numpy as np


def _try_import_dtw():
    try:
        from tslearn.metrics import cdist_dtw
        return cdist_dtw
    except Exception:
        return None


class KnowledgeBase:
    def __init__(self, n_patterns, lr=0.01, eps=1e-3, update_scale=1.0):
        self.n_patterns = n_patterns
        self.lr = lr
        self.eps = eps
        self.update_scale = update_scale
        self.A = np.zeros((n_patterns, n_patterns), dtype=float)
        self.sigma = np.ones((n_patterns, n_patterns), dtype=float)
        self.history = []

    def init_from_series(self, series_list):
        """
        series_list: list of 1D arrays, length = n_patterns
        """
        cdist_dtw = _try_import_dtw()
        series = np.array(series_list)
        if cdist_dtw is not None:
            dist = cdist_dtw(series, series)
        else:
            dist = np.linalg.norm(series[:, None, :] - series[None, :, :], axis=-1)
        sim = 1.0 / (1.0 + dist)
        self.A = sim
        self.sigma = np.ones_like(self.A)
        return self.A

    def update(self, U, actual_u, predicted_u):
        U = np.array(U, dtype=float).reshape(1, -1)
        delta = np.array(actual_u, dtype=float) - np.array(predicted_u, dtype=float)
        scaled = delta * self.update_scale
        self.A = self.A + self.lr * (U.T @ scaled.reshape(1, -1))
        self.history.append(
            {
                "U": U.flatten().tolist(),
                "actual": actual_u,
                "predicted": predicted_u,
                "delta": delta.tolist(),
                "scaled_delta": scaled.tolist(),
            }
        )

    def update_sigma(self, U, u):
        """
        简化的 sigma 收缩：按处方权重及效应大小衰减不确定性
        """
        U = np.array(U, dtype=float)
        u = np.array(u, dtype=float)
        decay = 1.0 - 0.1 * np.abs(np.outer(U, u))
        decay = np.clip(decay, 0.7, 1.0)
        self.sigma = self.sigma * decay

    def compute_utility(self, U, u):
        """
        计算信念缩减效用（简化版）
        """
        before = np.square(self.sigma).sum()
        sigma_tmp = self.sigma.copy()
        U = np.array(U, dtype=float)
        u = np.array(u, dtype=float)
        decay = 1.0 - 0.1 * np.abs(np.outer(U, u))
        decay = np.clip(decay, 0.7, 1.0)
        sigma_tmp = sigma_tmp * decay
        after = np.square(sigma_tmp).sum()
        return before - after

    def converged(self, prev_A):
        diff = np.linalg.norm(self.A - prev_A, ord="fro")
        return diff < self.eps
