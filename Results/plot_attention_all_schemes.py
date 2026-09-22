#!/usr/bin/env python3
"""Plot ToE-JM and TransformerJM attention across all visit schemes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCHEMES = (
    ("Scheme A", "All visits", "all"),
    ("Scheme B", "Binomial visits", "binomial"),
    ("Scheme C", "Continuous visits", "continuous"),
)
COLUMNS = (
    ("ToE-JM Survival Submodel", "ToE", "surv"),
    ("ToE-JM Longitudinal Submodel", "ToE", "long"),
    ("TransformerJM (Shared Attention)", "JM", "surv"),
)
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
    raise FileNotFoundError("Could not locate Results/attn.")


def load_pre_landmark_attention(
    root: Path,
    *,
    visit_type: str,
    model: str,
    branch: str,
    seed: int,
    censor: float,
    landmark: float,
    pred_steps: int,
) -> tuple[np.ndarray, Path]:
    path = (
        root
        / f"visit_{visit_type}"
        / f"seed{seed}"
        / f"c{censor:g}"
        / f"LT{landmark:g}_{branch}_crossattn_{model}.npy"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing attention tensor: {path}")

    attention = np.asarray(np.load(path), dtype=float)
    if attention.ndim != 2:
        raise ValueError(f"Expected a 2-D tensor, got {attention.shape}: {path}")

    history_positions = attention.shape[1] - max(pred_steps - 1, 0)
    if history_positions < 1:
        raise ValueError(
            f"Cannot infer observed history from {attention.shape}: {path}"
        )
    return attention[:, :history_positions], path


def plot_attention_bars(
    axis: plt.Axes,
    attention: np.ndarray,
    selected_steps: tuple[int, ...],
) -> None:
    valid_steps = [step for step in selected_steps if 1 <= step <= attention.shape[0]]
    if not valid_steps:
        raise ValueError(
            f"Prediction steps {selected_steps} are unavailable in {attention.shape}."
        )

    positions = np.arange(1, attention.shape[1] + 1)
    bar_width = 0.66 / len(valid_steps)
    offsets = (
        np.arange(len(valid_steps)) - (len(valid_steps) - 1) / 2
    ) * bar_width

    for index, step in enumerate(valid_steps):
        axis.bar(
            positions + offsets[index],
            attention[step - 1],
            width=bar_width,
            color=COLORS[index],
            alpha=0.82,
            label=str(step),
        )

    axis.set_xlim(0.5, attention.shape[1] + 0.5)
    axis.set_xticks(positions)
    axis.grid(axis="y", linewidth=0.55, alpha=0.32)
    axis.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--censor", type=float, default=0.4)
    parser.add_argument("--landmark", type=float, default=4.0)
    parser.add_argument("--pred-steps", type=int, default=6)
    parser.add_argument("--show-steps", type=int, nargs="+", default=(1, 3, 5))
    args = parser.parse_args()

    root = find_attention_root()
    panels: dict[tuple[int, int], np.ndarray] = {}
    source_paths: list[Path] = []

    for row, (_, _, visit_type) in enumerate(SCHEMES):
        for column, (_, model, branch) in enumerate(COLUMNS):
            attention, path = load_pre_landmark_attention(
                root,
                visit_type=visit_type,
                model=model,
                branch=branch,
                seed=args.seed,
                censor=args.censor,
                landmark=args.landmark,
                pred_steps=args.pred_steps,
            )
            panels[row, column] = attention
            source_paths.append(path)

    selected = []
    for attention in panels.values():
        for step in args.show_steps:
            if 1 <= step <= attention.shape[0]:
                values = attention[step - 1]
                selected.append(values[np.isfinite(values)])
    finite_values = np.concatenate([values for values in selected if values.size])
    ymax = 1.08 * float(finite_values.max()) if finite_values.size else 1.0

    fig, axes = plt.subplots(3, 3, figsize=(16.8, 10.4), sharey=True)
    fig.subplots_adjust(
        top=0.82,
        bottom=0.105,
        left=0.15,
        right=0.985,
        wspace=0.18,
        hspace=0.34,
    )

    for column, (title, _, _) in enumerate(COLUMNS):
        axes[0, column].set_title(title, fontsize=13, fontweight="bold", pad=10)

    for row, (scheme, description, _) in enumerate(SCHEMES):
        for column in range(len(COLUMNS)):
            plot_attention_bars(
                axes[row, column], panels[row, column], tuple(args.show_steps)
            )
            axes[row, column].set_ylim(0, ymax)

        position = axes[row, 0].get_position()
        fig.text(
            0.132,
            (position.y0 + position.y1) / 2,
            f"{scheme}\n{description}",
            ha="right",
            va="center",
            fontsize=12.5,
            fontweight="bold",
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=r"Prediction step $\nu$",
        loc="upper center",
        bbox_to_anchor=(0.57, 0.907),
        ncol=len(labels),
        frameon=False,
        columnspacing=1.4,
    )

    newest_source_time = max(path.stat().st_mtime for path in source_paths)
    source_date = np.datetime64(int(newest_source_time), "s").astype(str).split("T")[0]
    fig.suptitle(
        "Cross-attention comparison across visit schemes and submodels",
        fontsize=17,
        fontweight="bold",
        y=0.982,
    )
    fig.text(
        0.57,
        0.945,
        f"Seed {args.seed}; censoring {args.censor:g}; landmark time "
        f"{args.landmark:g}; stored attention tensors dated {source_date}",
        ha="center",
        fontsize=10.5,
        color="#444444",
    )
    fig.text(
        0.035,
        0.48,
        "Attention weight",
        rotation=90,
        ha="center",
        va="center",
        fontsize=14,
    )
    fig.text(
        0.57,
        0.038,
        r"Pre-landmark history index $k$",
        ha="center",
        va="center",
        fontsize=14,
    )

    stem = (
        f"crossattn_bar_seed{args.seed}_censor{round(args.censor * 100)}_"
        f"all_schemes_submodels_LT{args.landmark:g}"
    )
    png_path = root / f"{stem}.png"
    pdf_path = root / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    for path in source_paths:
        print(f"Source: {path}")


if __name__ == "__main__":
    main()
