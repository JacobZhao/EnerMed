import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from src.utils.data import build_cluster_index, sample_prescription_indices
from src.models.dlinear import DLinear
from src.models.patchtst import PatchTST
from src.models.itransformer import iTransformer


class TimeSeriesDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        if self.x.ndim == 2:
            self.x = self.x.unsqueeze(-1)
        if self.y.ndim == 2:
            self.y = self.y.unsqueeze(-1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def build_model(name, in_len, out_len, channels):
    if name == "dlinear":
        return DLinear(in_len=in_len, out_len=out_len, channels=channels, kernel_size=7, individual=True)
    if name == "patchtst":
        return PatchTST(in_len=in_len, out_len=out_len, channels=channels, patch_len=4, stride=4)
    if name == "itransformer":
        return iTransformer(in_len=in_len, out_len=out_len, channels=channels)
    raise ValueError(f"Unknown model: {name}")


class ModelTrainer:
    def __init__(
        self,
        x,
        y,
        labels,
        model_name,
        checkpoint_path,
        total_size=500,
        seed=42,
        epochs=5,
        lr=1e-4,
        batch_size=64,
        val_ratio=0.2,
        device=None,
    ):
        self.x = x
        self.y = y
        self.labels = labels
        self.total_size = total_size
        self.seed = seed
        self.cluster_index = build_cluster_index(labels)
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.val_ratio = val_ratio
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.dataset = TimeSeriesDataset(x, y)
        in_len = self.dataset[0][0].shape[0]
        out_len = self.dataset[0][1].shape[0]
        channels = self.dataset[0][0].shape[-1]
        self.model = build_model(model_name, in_len, out_len, channels).to(self.device)
        state = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state["model_state_dict"])

    def _mae_loader(self, loader):
        self.model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                pred = self.model(x)
                loss = torch.abs(pred - y).mean().item()
                total += loss * x.shape[0]
                count += x.shape[0]
        return total / max(count, 1)

    def evaluate_baseline(self):
        """
        返回当前模型在各模式上的基线 MAE。
        """
        maes = []
        for c in range(len(self.cluster_index)):
            idx = self.cluster_index.get(c, [])
            if len(idx) == 0:
                maes.append(0.0)
                continue
            subset = Subset(self.dataset, idx)
            loader = DataLoader(subset, batch_size=self.batch_size, shuffle=False)
            maes.append(self._mae_loader(loader))
        return maes

    def finetune_and_evaluate(self, U):
        """
        使用处方执行微调，并返回微调后的性能变化向量（after - baseline）。
        """
        baseline = self.evaluate_baseline()
        indices = sample_prescription_indices(self.cluster_index, U, self.total_size, seed=self.seed)
        subset = Subset(self.dataset, indices)
        train_loader, val_loader = self._make_loaders(subset)

        criterion = torch.nn.L1Loss().to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            self.model.train()
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                pred = self.model(x)
                loss = criterion(pred, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            _ = self._mae_loader(val_loader)

        after = self.evaluate_baseline()
        delta = (np.array(after) - np.array(baseline)).tolist()
        return delta, baseline, after

    def _make_loaders(self, subset):
        total = len(subset)
        val_size = int(total * self.val_ratio)
        train_size = total - val_size
        rng = np.random.default_rng(self.seed)
        indices = np.arange(total)
        rng.shuffle(indices)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]
        train_set = Subset(subset, train_idx)
        val_set = Subset(subset, val_idx)
        train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False)
        return train_loader, val_loader
