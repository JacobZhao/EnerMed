import argparse
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt

from train_utils import (
    set_seed,
    TimeSeriesDataset,
    make_loaders,
    train_one_model,
    save_checkpoint,
)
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
    set_seed(args.seed)
    x, y, labels = load_cluster_data(args.data_path)
    dataset = TimeSeriesDataset(x, y)
    in_len = dataset[0][0].shape[0]
    out_len = dataset[0][1].shape[0]
    channels = dataset[0][0].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)

    c0_idx = np.where(labels == 0)[0]
    if len(c0_idx) == 0:
        raise RuntimeError("C0 cluster has no samples.")
    c0_subset = torch.utils.data.Subset(dataset, c0_idx.tolist())
    c0_train_loader, c0_val_loader = make_loaders(c0_subset, args.batch_size, args.val_ratio, args.seed)

    for model_name in args.models:
        print(f"\n== Finetune {model_name} on C0 ==")
        model = build_model(model_name, in_len, out_len, channels)
        ckpt_path = os.path.join(args.checkpoint_dir, f"{model_name}_pretrained.pth")
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])

        best_state, best_val = train_one_model(
            model, c0_train_loader, c0_val_loader, device, epochs=args.epochs, lr=args.lr
        )
        config = {
            "model": model_name,
            "finetune_on": "C0",
            "in_len": in_len,
            "out_len": out_len,
            "channels": channels,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        }
        save_checkpoint(args.save_dir, f"{model_name}_finetuned_c0", best_state, config, best_val)

        model.load_state_dict(best_state)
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

        radar_path = os.path.join(args.plot_dir, f"{model_name}_finetuned_c0_radar.png")
        plot_radar(cluster_mae, f"{model_name} finetuned on C0", radar_path)
        print(f"{model_name} MAE per cluster: {cluster_mae}")
        print(f"Saved radar: {radar_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./dataset/selections/k7_selected_top500.pkl")
    parser.add_argument("--checkpoint_dir", default="./checkpoint/pretrain")
    parser.add_argument("--save_dir", default="./checkpoint/finetune")
    parser.add_argument("--plot_dir", default="./checkpoint/plots")
    parser.add_argument("--models", nargs="+", default=["itransformer", "patchtst", "dlinear"])
    parser.add_argument("--n_clusters", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(args)
