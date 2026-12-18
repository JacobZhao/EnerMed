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


def compute_cluster_mae(model, dataset, labels, n_clusters, batch_size, device):
    cluster_mae = []
    for c in range(n_clusters):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            cluster_mae.append(0.0)
            continue
        subset = torch.utils.data.Subset(dataset, idx.tolist())
        loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
        cluster_mae.append(mae_for_loader(model, loader, device))
    return cluster_mae


def plot_radar(ax, values, label, color):
    categories = [f"C{i}" for i in range(len(values))]
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False).tolist()
    values = values + values[:1]
    angles = angles + angles[:1]

    ax.plot(angles, values, color=color, linewidth=2, label=label)
    ax.fill(angles, values, color=color, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.grid(alpha=0.3)


def main(args):
    x, y, labels = load_cluster_data(args.data_path)
    dataset = TimeSeriesDataset(x, y)
    in_len = dataset[0][0].shape[0]
    out_len = dataset[0][1].shape[0]
    channels = dataset[0][0].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, len(args.models), figsize=(6 * len(args.models), 5), subplot_kw=dict(polar=True))
    if len(args.models) == 1:
        axes = [axes]

    for i, model_name in enumerate(args.models):
        ax = axes[i]
        model = build_model(model_name, in_len, out_len, channels)

        pre_ckpt = os.path.join(args.pretrain_dir, f"{model_name}_pretrained.pth")
        finetune_ckpt = os.path.join(args.finetune_dir, f"{model_name}_finetuned_c0_pretrained.pth")

        pre_state = torch.load(pre_ckpt, map_location="cpu")
        model.load_state_dict(pre_state["model_state_dict"])
        model.to(device)
        pre_mae = compute_cluster_mae(model, dataset, labels, args.n_clusters, args.batch_size, device)

        fin_state = torch.load(finetune_ckpt, map_location="cpu")
        model.load_state_dict(fin_state["model_state_dict"])
        model.to(device)
        fin_mae = compute_cluster_mae(model, dataset, labels, args.n_clusters, args.batch_size, device)

        plot_radar(ax, pre_mae, "pretrain", "teal")
        plot_radar(ax, fin_mae, "finetune C0", "crimson")
        ax.set_title(model_name)
        ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))

    save_path = os.path.join(args.save_dir, "radar_pre_vs_finetune_c0.png")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./dataset/selections/k7_selected_top500.pkl")
    parser.add_argument("--pretrain_dir", default="./checkpoint/pretrain")
    parser.add_argument("--finetune_dir", default="./checkpoint/finetune")
    parser.add_argument("--save_dir", default="./checkpoint/plots")
    parser.add_argument("--models", nargs="+", default=["itransformer", "patchtst", "dlinear"])
    parser.add_argument("--n_clusters", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(args)
