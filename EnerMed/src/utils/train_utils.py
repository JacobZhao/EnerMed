import os
import random
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_pickle_dataset(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["X"], data["Y"]


def split_dataset(dataset, val_ratio, seed):
    total = len(dataset)
    val_size = int(total * val_ratio)
    train_size = total - val_size
    indices = np.arange(total)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_loaders(dataset, batch_size, val_ratio, seed, num_workers=0):
    train_set, val_set = split_dataset(dataset, val_ratio, seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def train_one_model(model, train_loader, val_loader, device, epochs, lr):
    model.to(device)
    criterion = torch.nn.L1Loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_loss = evaluate(model, val_loader, device, criterion)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch}/{epochs} - Train: {total_loss / len(train_loader):.4f}  Val: {val_loss:.4f}")

    return best_state, best_val


def evaluate(model, loader, device, criterion):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            total += loss.item()
    return total / max(len(loader), 1)


def save_checkpoint(save_dir, name, state_dict, config, val_loss):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_pretrained.pth")
    torch.save({"model_state_dict": state_dict, "config": config, "val_loss": val_loss}, path)
    return path
