"""Compare cross-attention in the four model/visit situations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCENARIOS = (
    ("ToE-JM\nRegular visits", "visit_all", "ToE"),
    ("TransformerJM\nRegular visits", "visit_all", "JM"),
    ("ToE-JM\nIrregular visits", "visit_continuous", "ToE"),
    ("TransformerJM\nIrregular visits", "visit_continuous", "JM"),
)
BRANCHES = (("Survival attention", "surv"), ("Longitudinal attention", "long"))
COLORS = ("#4C78A8", "#F58518", "#54A24B", "#E45756")


def find_attn_root() -> Path:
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
        "Could not find Results/attn. Run from the project root, Results, "
        "or Results/attn."
    )


def load_attention(
    root: Path,
    visit: str,
    seed: int,
    censor: float,
    landmark: float,
    branch: str,
    model: str,
) -> np.ndarray:
    directory = root / visit / f"seed{seed}" / f"c{censor:g}"
    path = directory / f"LT{landmark:g}_{branch}_crossattn_{model}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing attention tensor: {path}")
    attention = np.asarray(np.load(path), dtype=float)
    if attention.ndim != 2:
        raise ValueError(f"Expected a 2-D attention tensor, got {attention.shape}: {path}")
    return attention


def pre_landmark_attention(attention: np.ndarray, pred_steps: int) -> np.ndarray:
    """Remove autoregressively appended future positions from an attention tensor."""
    history_positions = attention.shape[1] - max(pred_steps - 1, 0)
    if history_positions < 1:
        raise ValueError(
            f"Cannot infer pre-landmark history from shape {attention.shape} "
            f"and pred_steps={pred_steps}."
        )
    return attention[:, :history_positions]


def plot_bars(ax, attention: np.ndarray, selected_steps: tuple[int, ...]) -> None:
    valid_steps = [step for step in selected_steps if 1 <= step <= attention.shape[0]]
    if not valid_steps:
        raise ValueError(
            f"None of prediction steps {selected_steps} are present in shape {attention.shape}."
        )

    positions = np.arange(1, attention.shape[1] + 1)
    bar_width = 0.72 / len(valid_steps)
    offsets = (np.arange(len(valid_steps)) - (len(valid_steps) - 1) / 2) * bar_width

    for index, step in enumerate(valid_steps):
        ax.bar(
            positions + offsets[index],
            attention[step - 1],
            width=bar_width,
            color=COLORS[index % len(COLORS)],
            alpha=0.86,
            label=str(step),
        )

    ax.set_xlim(0.5, attention.shape[1] + 0.5)
    ax.set_xticks(positions)
    ax.grid(axis="y", linewidth=0.5, alpha=0.3)
    ax.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--censor", type=float, default=0.4)
    parser.add_argument("--landmark", type=float, default=4.0)
    parser.add_argument("--pred-steps", type=int, default=6)
    parser.add_argument("--show-steps", type=int, nargs="+", default=(1, 3, 5))
    args = parser.parse_args()

    root = find_attn_root()
    panels: dict[tuple[int, int], np.ndarray] = {}
    for column, (_, visit, model) in enumerate(SCENARIOS):
        for row, (_, branch) in enumerate(BRANCHES):
            attention = load_attention(
                root, visit, args.seed, args.censor, args.landmark, branch, model
            )
            panels[row, column] = pre_landmark_attention(attention, args.pred_steps)

    finite_values = np.concatenate(
        [array[np.isfinite(array)] for array in panels.values()]
    )
    ymax = float(finite_values.max()) if finite_values.size else 1.0
    ymax = 1.05 * ymax if ymax > 0 else 1.0

    fig, axes = plt.subplots(2, 4, figsize=(19, 8), sharey=True)
    fig.subplots_adjust(
        top=0.81, bottom=0.13, left=0.075, right=0.985, wspace=0.16, hspace=0.32
    )

    for column, (title, _, _) in enumerate(SCENARIOS):
        axes[0, column].set_title(title, fontsize=13, fontweight="bold", pad=10)
        for row in range(2):
            plot_bars(axes[row, column], panels[row, column], tuple(args.show_steps))
            axes[row, column].set_ylim(0, ymax)

    for row, (label, _) in enumerate(BRANCHES):
        axes[row, 0].set_ylabel(f"{label}\nAttention weight", fontsize=12)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=r"Prediction step $\nu$",
        loc="upper center",
        bbox_to_anchor=(0.55, 0.91),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.4,
    )
    fig.suptitle(
        f"Cross-attention comparison: seed {args.seed}, censoring {args.censor:g}, "
        f"landmark time {args.landmark:g}",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )
    fig.supxlabel(r"Pre-landmark history index $k$", fontsize=13, y=0.045)

    censor_percent = round(args.censor * 100)
    stem = (
        f"crossattn_bar_seed{args.seed}_censor{censor_percent}_"
        f"four_scenarios_LT{args.landmark:g}"
    )
    png_path = root / f"{stem}.png"
    pdf_path = root / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
