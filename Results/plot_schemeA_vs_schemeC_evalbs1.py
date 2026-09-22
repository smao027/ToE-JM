"""Plot the updated seed-1 Scheme A versus Scheme C attention comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SEED = 1
CENSOR = 0.4
LANDMARK = 4.0
PRED_STEPS = 6
SHOW_STEPS = (1, 3, 5)
EVAL_BATCH_SIZE = 1
JM_DROPOUT = 0.2
COLORS = ("#4C78A8", "#F58518", "#54A24B")


def find_attention_root() -> Path:
    current = Path.cwd().resolve()
    candidates = (
        current,
        current / "attn",
        current / "Results" / "attn",
        current.parent / "Results" / "attn",
        current.parent / "attn",
    )
    for candidate in candidates:
        if (candidate / "visit_all").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find Results/attn. Run this script from the project root, "
        "Results, or Results/attn."
    )


def load_pre_landmark_attention(
    root: Path, visit_type: str, branch: str, model: str
) -> np.ndarray:
    path = (
        root
        / f"visit_{visit_type}"
        / f"seed{SEED}"
        / f"c{CENSOR:g}"
        / f"LT{LANDMARK:g}_{branch}_crossattn_{model}.npy"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing attention tensor: {path}")

    attention = np.asarray(np.load(path), dtype=float)
    if attention.ndim != 2:
        raise ValueError(f"Expected a 2-D tensor, got {attention.shape}: {path}")

    # At step 6, five autoregressively generated future positions have been
    # appended. Remove those positions so every bar represents observed history.
    history_positions = attention.shape[1] - (PRED_STEPS - 1)
    if history_positions < 1:
        raise ValueError(f"Invalid attention shape {attention.shape}: {path}")
    return attention[:, :history_positions]


def plot_attention_bars(
    ax: plt.Axes,
    attention: np.ndarray,
    selected_steps: tuple[int, ...] = SHOW_STEPS,
    bar_width: float = 0.22,
) -> None:
    """Plot prediction-step attention as grouped bars over history positions."""
    valid_steps = [step for step in selected_steps if step <= attention.shape[0]]
    if not valid_steps:
        raise ValueError(
            f"Prediction steps {selected_steps} are unavailable in {attention.shape}."
        )

    positions = np.arange(1, attention.shape[1] + 1)
    offsets = (
        np.arange(len(valid_steps)) - (len(valid_steps) - 1) / 2
    ) * bar_width

    for index, step in enumerate(valid_steps):
        ax.bar(
            positions + offsets[index],
            attention[step - 1],
            width=bar_width,
            alpha=0.82,
            color=COLORS[index],
            label=str(step),
        )

    ax.set_xlim(0.5, attention.shape[1] + 0.5)
    ax.set_xticks(positions)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)


def main() -> None:
    root = find_attention_root()

    regular = (
        load_pre_landmark_attention(root, "all", "surv", "ToE"),
        load_pre_landmark_attention(root, "all", "long", "ToE"),
        load_pre_landmark_attention(root, "all", "surv", "JM"),
    )
    irregular = (
        load_pre_landmark_attention(root, "continuous", "surv", "ToE"),
        load_pre_landmark_attention(root, "continuous", "long", "ToE"),
        load_pre_landmark_attention(root, "continuous", "surv", "JM"),
    )
    panels = (regular, irregular)

    finite_values = np.concatenate(
        [array[np.isfinite(array)] for row in panels for array in row]
    )
    ymax = 1.05 * float(finite_values.max()) if finite_values.size else 1.0

    fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharey=True)
    fig.subplots_adjust(
        top=0.81,
        left=0.095,
        right=0.975,
        bottom=0.12,
        wspace=0.22,
        hspace=0.42,
    )

    column_titles = (
        "ToE-JM Survival Submodel",
        "ToE-JM Longitudinal Submodel",
        "TransformerJM",
    )
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=13)
        axes[1, column].set_title(title, fontsize=13)

    for row in range(2):
        for column in range(3):
            plot_attention_bars(axes[row, column], panels[row][column])
            axes[row, column].set_ylim(0, ymax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=r"Prediction step $\nu$",
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.54, 0.91),
        columnspacing=1.4,
    )

    fig.text(
        0.535,
        0.975,
        "Scheme A (Regular discrete-time visits)",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.535,
        axes[1, 0].get_position().y1 + 0.04,
        "Scheme C (Irregular continuous-time visits)",
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.535,
        0.938,
        f"Seed {SEED}; censoring {CENSOR:g}; landmark time {LANDMARK:g}; "
        f"test batch size {EVAL_BATCH_SIZE}; JM dropout {JM_DROPOUT:g}",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#444444",
    )
    fig.text(
        0.035,
        0.50,
        "Attention weight",
        rotation=90,
        ha="center",
        va="center",
        fontsize=14,
    )
    fig.text(
        0.535,
        0.05,
        r"Pre-landmark history index $k$",
        ha="center",
        va="center",
        fontsize=14,
    )

    stem = "crossattn_bar_seed1_censor40_schemeA_vs_schemeC_evalbs1"
    png_path = root / f"{stem}.png"
    pdf_path = root / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
