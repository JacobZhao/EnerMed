import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.utils.llm import LLMClient
from src.utils.data import load_clustered_selection
from src.knowledge.base import KnowledgeBase
from src.bed.generator import CandidateGenerator
from src.bed.optimizer import search_best_prescription
from src.agents.enermed_agent import EnerMedAgent
from src.models.trainer import ModelTrainer


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(base_dir, path_value):
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def plot_radar_compare(before, after, save_path):
    categories = [f"C{i}" for i in range(len(before))]
    angles = np.linspace(0, 2 * np.pi, len(before), endpoint=False).tolist()
    before = list(before) + [before[0]]
    after = list(after) + [after[0]]
    angles = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, before, color="teal", linewidth=2, label="baseline")
    ax.fill(angles, before, color="teal", alpha=0.15)
    ax.plot(angles, after, color="crimson", linewidth=2, label="finetuned")
    ax.fill(angles, after, color="crimson", alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_title("Baseline vs Finetuned")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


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


def plot_belief_evolution(snapshots, save_path):
    n = len(snapshots)
    if n == 0:
        return
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.2 * rows))
    axes = np.array(axes).reshape(rows, cols)

    all_vals = np.concatenate([snap["A"].ravel() for snap in snapshots])
    vmin, vmax = float(all_vals.min()), float(all_vals.max())

    for i, snap in enumerate(snapshots):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        im = ax.imshow(snap["A"], cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(f"Round {snap['round']}", fontsize=11)
        ax.set_xticks(range(len(snap["A"])))
        ax.set_yticks(range(len(snap["A"])))
        ax.tick_params(labelsize=8)
        ax.grid(False)

    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, pad=0.03)
    fig.tight_layout(pad=1.2)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    config_path = os.getenv("ENERMED_CONFIG", str(base_dir / "config" / "default.json"))
    cfg = load_config(config_path)

    cfg["data_path"] = resolve_path(base_dir, cfg["data_path"])
    cfg["model"]["checkpoint_path"] = resolve_path(base_dir, cfg["model"]["checkpoint_path"])
    cfg["output"]["radar_path"] = resolve_path(base_dir, cfg["output"]["radar_path"])
    cfg["output"]["belief_path"] = resolve_path(base_dir, cfg["output"]["belief_path"])

    x, y, labels = load_clustered_selection(cfg["data_path"])
    n_patterns = cfg["n_patterns"]

    kb = KnowledgeBase(
        n_patterns,
        lr=cfg["knowledge"]["lr"],
        eps=cfg["knowledge"]["eps"],
        update_scale=cfg["knowledge"].get("update_scale", 1.0),
    )
    centers = []
    for c in range(n_patterns):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            centers.append(np.zeros_like(y[0]))
        else:
            centers.append(np.mean(y[idx], axis=0))
    kb.init_from_series(centers)

    api_key = cfg["llm"].get("api_key")
    if not api_key:
        if "dashscope" in cfg["llm"]["base_url"]:
            api_key = os.getenv("DASHSCOPE_API_KEY")
        else:
            api_key = os.getenv("OPENAI_API_KEY")

    llm = LLMClient(
        api_base=cfg["llm"]["base_url"],
        api_key=api_key,
    )
    agent = EnerMedAgent(
        llm,
        model=cfg["llm"]["model"],
        n_patterns=n_patterns,
        n_samples=cfg["llm"]["n_samples"],
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"],
    )

    generator = CandidateGenerator(
        n_patterns,
        total_size=cfg["total_size"],
        min_weight=cfg["bed"]["min_weight"],
        seed=cfg["trainer"]["seed"],
    )

    trainer = ModelTrainer(
        x,
        y,
        labels,
        model_name=cfg["model"]["name"],
        checkpoint_path=cfg["model"]["checkpoint_path"],
        total_size=cfg["total_size"],
        seed=cfg["trainer"]["seed"],
        epochs=cfg["model"]["finetune_epochs"],
        lr=cfg["model"]["finetune_lr"],
        batch_size=cfg["model"]["batch_size"],
        val_ratio=cfg["model"]["val_ratio"],
    )

    recent_diffs = []
    snapshots = [{"round": 0, "A": kb.A.copy()}]
    for t in range(cfg["loop"]["max_rounds"]):
        prev_A = kb.A.copy()
        anchor = generator.get_anchor_pattern()
        candidates = generator.orthogonal_sampling(
            anchor,
            k=cfg["bed"]["candidates"],
            candidates=cfg["bed"]["pool"],
            max_nonzero=cfg["bed"].get("max_nonzero", 3),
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
        actual_u, baseline_u, after_u = trainer.finetune_and_evaluate(best_U)

        kb.update(best_U, actual_u, predicted_u)
        kb.update_sigma(best_U, actual_u)
        generator.update_usage(best_U)

        diff = np.linalg.norm(kb.A - prev_A, ord="fro")
        recent_diffs.append(diff)
        if len(recent_diffs) > cfg["loop"].get("convergence_patience", 3):
            recent_diffs.pop(0)
        snapshots.append(
            {
                "round": t + 1,
                "A": kb.A.copy(),
            }
        )

        print(f"[Round {t+1}] anchor={anchor} best_utility={best_score:.4f} A_diff={diff:.6f}")
        print(f"  best_U={np.round(best_U, 1).tolist()}")
        print(f"  predicted_u={np.round(predicted_u, 4).tolist()}")
        print(f"  actual_u_delta={np.round(actual_u, 4).tolist()}")
        print(f"  baseline_mae={np.round(baseline_u, 4).tolist()}")
        print(f"  after_mae={np.round(after_u, 4).tolist()}")
        min_rounds = cfg["loop"].get("min_rounds", 1)
        patience = cfg["loop"].get("convergence_patience", 3)
        if t + 1 >= min_rounds and len(recent_diffs) == patience and all(d < kb.eps for d in recent_diffs):
            print("Belief matrix converged. Stop exploration.")
            break

    final_U, score = search_best_prescription(kb, samples=300, seed=cfg["trainer"]["seed"])
    final_U = quantize_weights(final_U, step=0.1)
    print("Final prescription (weights):", final_U)
    print("Expected utility score:", score)

    finetune_delta, baseline_u, after_u = trainer.finetune_and_evaluate(final_U)
    radar_path = cfg.get("output", {}).get("radar_path", "./data/plots/final_radar_compare.png")
    os.makedirs(os.path.dirname(radar_path), exist_ok=True)
    plot_radar_compare(baseline_u, after_u, radar_path)
    print("Saved radar:", radar_path)

    belief_path = cfg.get("output", {}).get("belief_path", "./data/plots/belief_evolution.png")
    os.makedirs(os.path.dirname(belief_path), exist_ok=True)
    plot_belief_evolution(snapshots, belief_path)
    print("Saved belief evolution:", belief_path)


if __name__ == "__main__":
    main()
