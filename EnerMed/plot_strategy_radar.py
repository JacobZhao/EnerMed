import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.agents.enermed_agent import EnerMedAgent
from src.bed.generator import CandidateGenerator
from src.bed.optimizer import search_best_prescription
from src.knowledge.base import KnowledgeBase
from src.models.trainer import ModelTrainer, TimeSeriesDataset, build_model
from src.utils.data import build_cluster_index, load_clustered_selection, sample_prescription_indices
from src.utils.llm import LLMClient


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(base_dir, path_value):
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def quantize_weights(weights, step=0.1):
    weights = np.array(weights, dtype=float)
    if weights.sum() <= 0:
        out = np.zeros_like(weights)
        out[0] = 1.0
        return out
    raw = weights / weights.sum() * round(1.0 / step)
    base = np.floor(raw).astype(int)
    remainder = int(round(1.0 / step) - base.sum())
    frac = raw - base
    if remainder > 0:
        order = np.argsort(-frac)
        for i in range(remainder):
            base[order[i % len(base)]] += 1
    elif remainder < 0:
        order = np.argsort(frac)
        for i in range(-remainder):
            idx = order[i % len(base)]
            if base[idx] > 0:
                base[idx] -= 1
    return base * step


def build_llm(cfg):
    api_key = cfg["llm"].get("api_key")
    if not api_key:
        if "dashscope" in cfg["llm"]["base_url"]:
            api_key = os.getenv("DASHSCOPE_API_KEY")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
    llm = LLMClient(api_base=cfg["llm"]["base_url"], api_key=api_key)
    return EnerMedAgent(
        llm,
        model=cfg["llm"]["model"],
        n_patterns=cfg["n_patterns"],
        n_samples=cfg["llm"]["n_samples"],
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"],
    )


def make_trainer(cfg, x, y, labels, total_size=None):
    return ModelTrainer(
        x,
        y,
        labels,
        model_name=cfg["model"]["name"],
        checkpoint_path=cfg["model"]["checkpoint_path"],
        total_size=total_size if total_size is not None else cfg["total_size"],
        seed=cfg["trainer"]["seed"],
        epochs=cfg["model"]["finetune_epochs"],
        lr=cfg["model"]["finetune_lr"],
        batch_size=cfg["model"]["batch_size"],
        val_ratio=cfg["model"]["val_ratio"],
    )


def split_support_eval(labels, eval_ratio=0.5, seed=42):
    rng = np.random.default_rng(seed)
    support_idx = []
    eval_idx = []
    cluster_index = build_cluster_index(labels)
    for c in sorted(cluster_index):
        idx = np.array(cluster_index[c], dtype=int)
        rng.shuffle(idx)
        n_eval = int(len(idx) * eval_ratio)
        eval_idx.extend(idx[:n_eval].tolist())
        support_idx.extend(idx[n_eval:].tolist())
    return np.array(support_idx, dtype=int), np.array(eval_idx, dtype=int)


def load_fresh_model(cfg, dataset):
    in_len = dataset[0][0].shape[0]
    out_len = dataset[0][1].shape[0]
    channels = dataset[0][0].shape[-1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg["model"]["name"], in_len, out_len, channels).to(device)
    state = torch.load(cfg["model"]["checkpoint_path"], map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    return model, device


def cluster_mae(model, dataset, eval_cluster_index, batch_size, device):
    model.eval()
    maes = []
    with torch.no_grad():
        for c in sorted(eval_cluster_index):
            idx = eval_cluster_index[c]
            if len(idx) == 0:
                maes.append(0.0)
                continue
            loader = DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=False)
            total = 0.0
            count = 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = torch.abs(pred - y).mean().item()
                total += loss * x.shape[0]
                count += x.shape[0]
            maes.append(total / max(count, 1))
    return maes


def finetune_model(model, dataset, train_indices, cfg, device, budget_size):
    if len(train_indices) == 0:
        return model
    rng = np.random.default_rng(cfg["trainer"]["seed"])
    indices = np.array(train_indices, dtype=int)
    rng.shuffle(indices)
    val_size = max(1, int(len(indices) * cfg["model"]["val_ratio"]))
    train_idx = indices[val_size:]
    val_idx = indices[:val_size]
    if len(train_idx) == 0:
        train_idx = indices
        val_idx = indices[: min(len(indices), cfg["model"]["batch_size"])]

    train_loader = DataLoader(Subset(dataset, train_idx.tolist()), batch_size=cfg["model"]["batch_size"], shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx.tolist()), batch_size=cfg["model"]["batch_size"], shuffle=False)

    criterion = torch.nn.L1Loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["model"]["finetune_lr"])
    max_steps = int(np.ceil(budget_size / cfg["model"]["batch_size"])) * cfg["model"]["finetune_epochs"]
    steps = 0
    while steps < max_steps:
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
            if steps >= max_steps:
                break
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _ = criterion(model(x), y)
    return model


def run_prescription_on_split(cfg, dataset, support_cluster_index, eval_cluster_index, weights, total_size, budget_size):
    model, device = load_fresh_model(cfg, dataset)
    baseline = cluster_mae(model, dataset, eval_cluster_index, cfg["model"]["batch_size"], device)
    train_indices = sample_prescription_indices(
        support_cluster_index, weights, total_size, seed=cfg["trainer"]["seed"], round_decimals=1
    )
    model = finetune_model(model, dataset, train_indices, cfg, device, budget_size=budget_size)
    after = cluster_mae(model, dataset, eval_cluster_index, cfg["model"]["batch_size"], device)
    delta = (np.array(after) - np.array(baseline)).tolist()
    return delta, baseline, after


def run_indices_on_split(cfg, dataset, eval_cluster_index, train_indices, budget_size):
    model, device = load_fresh_model(cfg, dataset)
    baseline = cluster_mae(model, dataset, eval_cluster_index, cfg["model"]["batch_size"], device)
    model = finetune_model(model, dataset, train_indices, cfg, device, budget_size=budget_size)
    after = cluster_mae(model, dataset, eval_cluster_index, cfg["model"]["batch_size"], device)
    delta = (np.array(after) - np.array(baseline)).tolist()
    return delta, baseline, after


def search_bed_prescription(cfg, dataset, labels, support_cluster_index, eval_cluster_index):
    n_patterns = cfg["n_patterns"]
    kb = KnowledgeBase(
        n_patterns,
        lr=cfg["knowledge"]["lr"],
        eps=cfg["knowledge"]["eps"],
        update_scale=cfg["knowledge"].get("update_scale", 1.0),
    )

    y = dataset.y.squeeze(-1).cpu().numpy()
    centers = []
    for c in range(n_patterns):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            centers.append(np.zeros_like(y[0]))
        else:
            centers.append(np.mean(y[idx], axis=0))
    kb.init_from_series(centers)

    agent = build_llm(cfg)
    generator = CandidateGenerator(
        n_patterns,
        total_size=cfg["total_size"],
        min_weight=cfg["bed"]["min_weight"],
        seed=cfg["trainer"]["seed"],
    )

    recent_diffs = []
    for t in range(cfg["loop"]["max_rounds"]):
        prev_A = kb.A.copy()
        anchor = generator.get_anchor_pattern()
        candidates = generator.orthogonal_sampling(
            anchor,
            k=cfg["bed"]["candidates"],
            candidates=cfg["bed"]["pool"],
            max_nonzero=cfg["bed"].get("max_nonzero", 5),
        )

        candidate_scores = []
        for U in candidates:
            predicted_samples = agent.predict_outcomes(kb.A, [U.tolist()], kb.history)
            utilities = [kb.compute_utility(U, u) for u in predicted_samples]
            expected_utility = float(np.mean(utilities))
            candidate_scores.append((U, predicted_samples, expected_utility))

        candidate_scores.sort(key=lambda x: x[2], reverse=True)
        best_U, best_preds, best_score = candidate_scores[0]
        predicted_u = best_preds[0]

        actual_u, _, _ = run_prescription_on_split(
            cfg, dataset, support_cluster_index, eval_cluster_index, best_U, cfg["total_size"], cfg["total_size"]
        )

        kb.update(best_U, actual_u, predicted_u)
        kb.update_sigma(best_U, actual_u)
        generator.update_usage(best_U)

        diff = np.linalg.norm(kb.A - prev_A, ord="fro")
        recent_diffs.append(diff)
        if len(recent_diffs) > cfg["loop"].get("convergence_patience", 3):
            recent_diffs.pop(0)

        print(
            f"[BED round {t + 1}] anchor={anchor} utility={best_score:.4f} "
            f"U={np.round(best_U, 1).tolist()}"
        )

        min_rounds = cfg["loop"].get("min_rounds", 1)
        patience = cfg["loop"].get("convergence_patience", 3)
        if t + 1 >= min_rounds and len(recent_diffs) == patience and all(d < kb.eps for d in recent_diffs):
            break

    final_u, _ = search_best_prescription(kb, samples=300, seed=cfg["trainer"]["seed"])
    return quantize_weights(final_u, step=0.1)


def evaluate_strategy(
    cfg, dataset, support_cluster_index, eval_cluster_index, strategy_name, weights, total_size, budget_size
):
    _, baseline, after = run_prescription_on_split(
        cfg, dataset, support_cluster_index, eval_cluster_index, weights, total_size, budget_size
    )
    print(f"{strategy_name}: baseline={np.round(baseline, 4).tolist()}")
    print(f"{strategy_name}: after={np.round(after, 4).tolist()}")
    return baseline, after


def plot_radar_2x2(categories, baseline, strategy_results, save_path):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "figure.dpi": 150,
        }
    )
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    all_values = list(baseline)
    for values in strategy_results.values():
        all_values.extend(values)
    r_min = max(0.0, min(all_values) * 0.95)
    r_max = max(all_values) * 1.08
    yticks = np.linspace(r_min, r_max, 7)
    sparse_labels = [f"{tick:.2f}" if i % 2 == 0 else "" for i, tick in enumerate(yticks)]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    keys = ["baseline", "bed", "worst", "all"]
    colors = {
        "baseline": "#1f77b4",
        "bed": "#d62728",
        "worst": "#2ca02c",
        "all": "#9467bd",
    }
    baseline_outline = "#b3b3b3"

    for idx, (ax, key) in enumerate(zip(axes, keys)):
        values = baseline if key == "baseline" else strategy_results[key]
        values = list(values) + values[:1]
        if key != "baseline":
            base_values = list(baseline) + baseline[:1]
            ax.plot(angles, base_values, color=baseline_outline, linewidth=1.6, linestyle="--", alpha=0.9)
        ax.plot(angles, values, color=colors[key], linewidth=2.4)
        ax.fill(angles, values, color=colors[key], alpha=0.18)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(r_min, r_max)
        ax.set_yticks(yticks)
        ax.grid(alpha=0.35)
        ax.spines["polar"].set_alpha(0.5)
        if idx != 0:
            ax.set_yticklabels([])
        else:
            ax.set_yticklabels(sparse_labels)
            ax.tick_params(axis="y", labelsize=10)

    fig.tight_layout(pad=1.2)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    cfg = load_config(base_dir / "config" / "default.json")
    cfg["data_path"] = resolve_path(base_dir, cfg["data_path"])
    cfg["model"]["checkpoint_path"] = resolve_path(base_dir, cfg["model"]["checkpoint_path"])

    x, y, labels = load_clustered_selection(cfg["data_path"])
    dataset = TimeSeriesDataset(x, y)
    support_idx, eval_idx = split_support_eval(labels, eval_ratio=0.5, seed=cfg["trainer"]["seed"])
    support_labels = labels[support_idx]
    eval_labels = labels[eval_idx]
    support_cluster_index = build_cluster_index(support_labels)
    support_cluster_index = {c: support_idx[np.array(v, dtype=int)].tolist() for c, v in support_cluster_index.items()}
    eval_cluster_index = build_cluster_index(eval_labels)
    eval_cluster_index = {c: eval_idx[np.array(v, dtype=int)].tolist() for c, v in eval_cluster_index.items()}
    categories = [f"C{i}" for i in range(cfg["n_patterns"])]

    baseline_model, device = load_fresh_model(cfg, dataset)
    baseline = cluster_mae(baseline_model, dataset, eval_cluster_index, cfg["model"]["batch_size"], device)
    worst_pattern = int(np.argmax(baseline))
    print(f"Worst pattern by baseline MAE: C{worst_pattern}")
    print(f"Baseline: {np.round(baseline, 4).tolist()}")

    try:
        bed_weights = search_bed_prescription(cfg, dataset, labels, support_cluster_index, eval_cluster_index)
    except Exception as exc:
        fallback = cfg.get("bed", {}).get("fallback_weights", [0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1])
        bed_weights = np.array(fallback, dtype=float)
        print(f"BED search failed, use fallback prescription due to: {exc}")
    print(f"BED-LLM final prescription: {np.round(bed_weights, 1).tolist()}")

    one_hot = np.zeros(cfg["n_patterns"], dtype=float)
    one_hot[worst_pattern] = 1.0

    _, bed_after = evaluate_strategy(
        cfg, dataset, support_cluster_index, eval_cluster_index, "BED", bed_weights, cfg["total_size"], cfg["total_size"]
    )
    _, worst_after = evaluate_strategy(
        cfg, dataset, support_cluster_index, eval_cluster_index, "Worst-pattern", one_hot, cfg["total_size"], cfg["total_size"]
    )
    all_support_indices = []
    for c in sorted(support_cluster_index):
        all_support_indices.extend(support_cluster_index[c])
    rng = np.random.default_rng(cfg["trainer"]["seed"])
    all_train_indices = rng.choice(
        np.array(all_support_indices, dtype=int),
        size=min(cfg["total_size"], len(all_support_indices)),
        replace=False,
    ).tolist()
    _, _, all_after = run_indices_on_split(
        cfg, dataset, eval_cluster_index, all_train_indices, budget_size=cfg["total_size"]
    )
    print(f"All-data: baseline={np.round(baseline, 4).tolist()}")
    print(f"All-data: after={np.round(all_after, 4).tolist()}")

    strategy_results = {
        "bed": bed_after,
        "worst": worst_after,
        "all": all_after,
    }
    save_path = base_dir / "data" / "plots" / "strategy_radar_2x2.png"
    plot_radar_2x2(categories, baseline, strategy_results, str(save_path))
    print(f"Saved figure: {save_path}")


if __name__ == "__main__":
    main()
