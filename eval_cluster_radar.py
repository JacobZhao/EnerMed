import argparse
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt

from train_utils import TimeSeriesDataset
from model.dlinear import DLinear
from model.patchtst import PatchTST
from model.itransformer import iTransformer


def build_model(name, in_len, out_len, channels):
    if name == "dlinear":
        return DLinear(in_len=in_len, out_len=out_len, channels=channels, kernel_size=7, individual=True)
    if name == "patchtst":
        return PatchTST(in_len=in_len, out_len=out_len, channels=channels, patch_len=4, stride=4)
    if name == "itransformer":
        return iTransformer(in_len=in_len, out_len=out_len, channels=channels)
    raise ValueError(f"Unknown model: {name}")


def load_cluster_data(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    x = data["X"]
    y = data["Y"]
    labels = np.array(data["labels"])
    return x, y, labels


def mae_for_loader(model, loader, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = torch.abs(pred - y).mean().item()
            total += loss * x.shape[0]
            count += x.shape[0]
    return total / max(count, 1)


def plot_radar(values, title, save_path):
    categories = [f"C{i}" for i in range(len(values))]
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False).tolist()
    values = values + values[:1]
    angles = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, values, color="teal", linewidth=2)
    ax.fill(angles, values, color="teal", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_title(title, y=1.08)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main(args):
    x, y, labels = load_cluster_data(args.data_path)
    dataset = TimeSeriesDataset(x, y)
    in_len = dataset[0][0].shape[0]
    out_len = dataset[0][1].shape[0]
    channels = dataset[0][0].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    for model_name in args.models:
        model = build_model(model_name, in_len, out_len, channels)
        ckpt_path = os.path.join(args.checkpoint_dir, f"{model_name}_pretrained.pth")
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        model.to(device)

        cluster_mae = []
        for c in range(args.n_clusters):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                cluster_mae.append(0.0)
                continue
            subset = torch.utils.data.Subset(dataset, idx.tolist())
            loader = torch.utils.data.DataLoader(subset, batch_size=args.batch_size, shuffle=False)
            cluster_mae.append(mae_for_loader(model, loader, device))

        save_path = os.path.join(args.save_dir, f"{model_name}_cluster_mae_radar.png")
        plot_radar(cluster_mae, f"{model_name} MAE by cluster", save_path)
        print(f"{model_name} MAE per cluster: {cluster_mae}")
        print(f"Saved radar: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./dataset/selections/k7_selected_top500.pkl")
    parser.add_argument("--checkpoint_dir", default="./checkpoint/pretrain")
    parser.add_argument("--save_dir", default="./dataset/plots/radar")
    parser.add_argument("--models", nargs="+", default=["itransformer", "patchtst", "dlinear"])
    parser.add_argument("--n_clusters", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(args)
