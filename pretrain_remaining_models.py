import argparse
import torch

from train_utils import set_seed, TimeSeriesDataset, load_pickle_dataset, make_loaders, train_one_model, save_checkpoint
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


def main(args):
    set_seed(args.seed)
    x, y = load_pickle_dataset(args.data_path)
    if args.max_samples is not None:
        x = x[: args.max_samples]
        y = y[: args.max_samples]

    dataset = TimeSeriesDataset(x, y)
    train_loader, val_loader = make_loaders(dataset, args.batch_size, args.val_ratio, args.seed)

    in_len = dataset[0][0].shape[0]
    out_len = dataset[0][1].shape[0]
    channels = dataset[0][0].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    for model_name in args.models:
        print(f"\n== Training {model_name} ==")
        model = build_model(model_name, in_len, out_len, channels)
        best_state, best_val = train_one_model(
            model, train_loader, val_loader, device, epochs=args.epochs, lr=args.lr
        )
        config = {
            "model": model_name,
            "in_len": in_len,
            "out_len": out_len,
            "channels": channels,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        }
        path = save_checkpoint(args.save_dir, model_name, best_state, config, best_val)
        print(f"Saved checkpoint: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./dataset/selections/k7_remaining.pkl")
    parser.add_argument("--save_dir", default="./checkpoint/pretrain")
    parser.add_argument("--models", nargs="+", default=["itransformer", "patchtst", "dlinear"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(args)
