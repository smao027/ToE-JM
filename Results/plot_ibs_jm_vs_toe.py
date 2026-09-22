#!/usr/bin/env python3
"""Plot the latest complete JM-versus-ToE iBS comparison."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCHEMES = {
    "Scheme A": "all",
    "Scheme B": "binomial",
    "Scheme C": "continuous",
}
MODELS = ("JM", "ToE")
LANDMARKS = (4, 6.5, 9)
COLORS = {"JM": "#4C78A8", "ToE": "#F58518"}


def parse_array(value: str) -> np.ndarray:
    result = np.asarray(ast.literal_eval(str(value)), dtype=float)
    if result.shape != (len(LANDMARKS),):
        raise ValueError(f"Expected {len(LANDMARKS)} iBS values, got {result.shape}")
    return result


def latest_complete_block(
    data: pd.DataFrame,
    *,
    model: str,
    visit_type: str,
    opt: str,
    censor: float,
    seeds: int,
) -> tuple[pd.DataFrame, int, int]:
    """Return the final contiguous block containing seeds 1..seeds exactly once."""
    expected = np.arange(1, seeds + 1)
    starts = data.index[
        (data["model"] == model)
        & (data["visit_type"] == visit_type)
        & (data["opt"] == opt)
        & np.isclose(data["censor_rate"], censor)
        & (data["seed"] == 1)
    ].tolist()

    for start in reversed(starts):
        block = data.iloc[start : start + seeds]
        if len(block) != seeds:
            continue
        matches = (
            block["model"].eq(model).all()
            and block["visit_type"].eq(visit_type).all()
            and block["opt"].eq(opt).all()
            and np.isclose(block["censor_rate"], censor).all()
            and np.array_equal(block["seed"].to_numpy(), expected)
        )
        if matches:
            # Add two for the CSV header and one-based line numbering.
            return block.copy(), start + 2, start + seeds + 1

    raise ValueError(
        f"No complete seeds 1-{seeds} block for model={model}, "
        f"visit_type={visit_type}, opt={opt}, censor={censor}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "ToE_summary_metric_0.4.csv",
    )
    parser.add_argument("--censor", type=float, default=0.4)
    parser.add_argument("--opt", default="none", choices=("none", "nonlinear"))
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    summaries: list[dict[str, object]] = []
    plot_values: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for scheme, visit_type in SCHEMES.items():
        for model in MODELS:
            block, csv_line_start, csv_line_end = latest_complete_block(
                data,
                model=model,
                visit_type=visit_type,
                opt=args.opt,
                censor=args.censor,
                seeds=args.seeds,
            )
            values = np.stack(block["iBS_array"].map(parse_array))
            mean = np.nanmean(values, axis=0)
            sd = np.nanstd(values, axis=0, ddof=1)
            plot_values[scheme, model] = mean, sd

            row: dict[str, object] = {
                "scheme": scheme,
                "visit_type": visit_type,
                "model": model,
                "n": len(block),
                "seed_min": int(block["seed"].min()),
                "seed_max": int(block["seed"].max()),
                "csv_line_start": csv_line_start,
                "csv_line_end": csv_line_end,
            }
            for landmark, mean_value, sd_value in zip(LANDMARKS, mean, sd):
                row[f"LT_{landmark:g}_mean"] = mean_value
                row[f"LT_{landmark:g}_sd"] = sd_value
            summaries.append(row)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), sharey=True)
    x = np.arange(len(LANDMARKS))
    width = 0.36

    all_upper = [
        float(np.nanmax(mean + sd))
        for mean, sd in plot_values.values()
    ]
    ymax = max(all_upper) * 1.18

    for axis, scheme in zip(axes, SCHEMES):
        for model_index, model in enumerate(MODELS):
            mean, sd = plot_values[scheme, model]
            offset = (model_index - 0.5) * width
            bars = axis.bar(
                x + offset,
                mean,
                width,
                yerr=sd,
                capsize=4,
                color=COLORS[model],
                edgecolor="white",
                linewidth=0.8,
                alpha=0.92,
                label=model,
                error_kw={"elinewidth": 1.1, "capthick": 1.1},
            )
            for bar, mean_value, sd_value in zip(bars, mean, sd):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean_value + sd_value + ymax * 0.018,
                    f"{mean_value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    rotation=0,
                )

        axis.set_title(f"{scheme}\n({SCHEMES[scheme]} visits)", fontweight="bold")
        axis.set_xticks(x, [f"LT = {landmark:g}" for landmark in LANDMARKS])
        axis.set_ylim(0, ymax)
        axis.grid(axis="y", alpha=0.28, linewidth=0.7)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("Mean integrated Brier score (iBS)\nLower is better")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        f"JM vs ToE iBS comparison ({args.seeds} seeds, "
        f"{args.censor:.0%} censoring, linear setting)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.015,
        "Bars show mean ± SD; JM uses 7 decoder layers and ToE uses 1 decoder layer with adaptive weight.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(top=0.79, bottom=0.17, left=0.08, right=0.985, wspace=0.12)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ibs_jm_vs_toe_{args.opt}_censor{round(args.censor * 100)}_seeds1-{args.seeds}_bar"
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    csv_path = args.output_dir / f"{stem}_summary.csv"
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(csv_path, index=False)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
