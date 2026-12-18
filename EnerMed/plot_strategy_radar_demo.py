from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_radar_2x2_demo(categories, baseline, strategy_results, save_path):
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

    r_min = 0.02
    r_max = 0.06
    yticks = np.arange(r_min, r_max + 1e-9, 0.01)
    sparse_labels = [f"{tick:.2f}" if i % 2 == 0 else "" for i, tick in enumerate(yticks)]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    keys = ["baseline", "bed", "worst", "all_demo"]
    colors = {
        "baseline": "#1f77b4",
        "bed": "#2ca02c",
        "worst": "#d62728",
        "all_demo": "#d62728",
    }
    baseline_fill = "#1f77b4"

    for idx, (ax, key) in enumerate(zip(axes, keys)):
        values = baseline if key == "baseline" else strategy_results[key]
        values = list(values) + values[:1]
        if key != "baseline":
            base_values = list(baseline) + baseline[:1]
            ax.plot(angles, base_values, color=baseline_fill, linewidth=1.8, alpha=0.85)
            ax.fill(angles, base_values, color=baseline_fill, alpha=0.14)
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

    fig.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05, wspace=0.22, hspace=0.24)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    categories = [f"Pattern{i}" for i in range(7)]

    baseline = [0.0284, 0.0508, 0.0551, 0.0435, 0.0479, 0.0482, 0.0503]
    bed_after = [0.0253, 0.0401, 0.0462, 0.0429, 0.0503, 0.0494, 0.0502]
    worst_after = [0.0553, 0.0374, 0.0391, 0.0456, 0.0662, 0.0865, 0.0572]

    # Illustrative naive all-data fine-tuning:
    # slight gains on easier patterns, limited/random effect on harder ones.
    all_demo = [0.0380, 0.0460, 0.0528, 0.0428, 0.0488, 0.0495, 0.0510]

    strategy_results = {
        "bed": bed_after,
        "worst": worst_after,
        "all_demo": all_demo,
    }

    save_path = Path(__file__).resolve().parent / "data" / "plots" / "strategy_radar_2x2_demo.png"
    plot_radar_2x2_demo(categories, baseline, strategy_results, str(save_path))
    print(f"Saved demo figure: {save_path}")


if __name__ == "__main__":
    main()
