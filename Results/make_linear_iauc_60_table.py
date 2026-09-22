#!/usr/bin/env python3
"""Create the 60% censoring iAUC LaTeX table from per-seed results."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "ToE_summary_metric_0.6.csv"
TEX_OUTPUT = ROOT / "linear_iauc_60.tex"
CSV_OUTPUT = ROOT / "linear_iauc_60_summary.csv"
AUDIT_OUTPUT = ROOT / "linear_iauc_60_audit.json"

VISITS = {
    "Scheme A": "all",
    "Scheme B": "binomial",
    "Scheme C": "continuous",
}
MODELS = {
    "ToE": "ToE",
    "TransformerJM": "JM",
}
LANDMARKS = ("LT = 4", "LT = 6.5", "LT = 9")
KEY = ["visit_type", "model", "seed"]


def parse_array(value: str) -> np.ndarray:
    return np.asarray(
        ast.literal_eval(str(value).replace("nan", "None")), dtype=float
    )


def summarize(arrays: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.stack(arrays.to_list())
    return (
        np.nanmean(values, axis=0),
        np.nanstd(values, axis=0, ddof=1),
        np.isfinite(values).sum(axis=0),
    )


def cell(mean: float, sd: float) -> str:
    return f"{mean:.3f} $\\pm$ {sd:.2f}"


def main() -> None:
    raw = pd.read_csv(INPUT)
    selected = raw.loc[
        (raw["censor_rate"] == 0.6) & (raw["opt"] == "none")
    ].copy()

    duplicate_groups = []
    duplicate_groups_identical = True
    for key, group in selected.groupby(KEY, sort=False):
        if len(group) > 1:
            duplicate_groups.append(key)
            first = group.iloc[0]
            if not all(first.equals(group.iloc[index]) for index in range(1, len(group))):
                duplicate_groups_identical = False

    if not duplicate_groups_identical:
        raise ValueError("Duplicate result keys contain non-identical rows")

    data = selected.drop_duplicates(KEY, keep="last").copy()
    expected = {
        (visit_type, model, seed)
        for visit_type in VISITS.values()
        for model in MODELS.values()
        for seed in range(1, 31)
    }
    observed = set(data[KEY].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(
            f"Incomplete result grid; missing={sorted(expected-observed)}, "
            f"unexpected={sorted(observed-expected)}"
        )

    data["iAUC"] = data["iAUC_array"].map(parse_array)
    data["truth_iAUC"] = data["true_iauc_array"].map(parse_array)

    # The supplied table convention uses Scheme A's truth once above all schemes.
    truth_data = data.loc[data["visit_type"] == "all"].drop_duplicates(
        ["visit_type", "seed"]
    )
    truth_mean, truth_sd, truth_n = summarize(truth_data["truth_iAUC"])

    summaries: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    csv_rows = []
    csv_rows.append(
        {
            "visit_design": "Reference",
            "visit_type": "all",
            "model": "Truth",
            "n_seeds": int(truth_data["seed"].nunique()),
            **{
                f"LT_{landmark}_{stat}": value
                for landmark, mean, sd, n in zip(
                    ("4", "6.5", "9"), truth_mean, truth_sd, truth_n
                )
                for stat, value in (
                    ("mean", float(mean)),
                    ("sd", float(sd)),
                    ("n", int(n)),
                )
            },
        }
    )

    for scheme, visit_type in VISITS.items():
        for display_model, model in MODELS.items():
            subset = data.loc[
                (data["visit_type"] == visit_type) & (data["model"] == model)
            ]
            mean, sd, n = summarize(subset["iAUC"])
            summaries[(scheme, display_model)] = (mean, sd, n)
            csv_rows.append(
                {
                    "visit_design": scheme,
                    "visit_type": visit_type,
                    "model": display_model,
                    "n_seeds": int(subset["seed"].nunique()),
                    **{
                        f"LT_{landmark}_{stat}": value
                        for landmark, m, s, count in zip(
                            ("4", "6.5", "9"), mean, sd, n
                        )
                        for stat, value in (
                            ("mean", float(m)),
                            ("sd", float(s)),
                            ("n", int(count)),
                        )
                    },
                }
            )

    row_end = r" \\"
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Linear setting: dynamic prediction performance (iAUC) under 60\% censoring across visit designs.}",
        r"\label{tab:linear_iauc_60}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        "Visit design & Model & LT = 4 & LT = 6.5 & LT = 9" + row_end,
        r"\midrule",
        " & Truth & "
        + " & ".join(cell(m, s) for m, s in zip(truth_mean, truth_sd))
        + row_end,
        r"\midrule[\heavyrulewidth]",
    ]
    for scheme_index, scheme in enumerate(VISITS):
        for model_index, display_model in enumerate(MODELS):
            mean, sd, _ = summaries[(scheme, display_model)]
            design = rf"\textbf{{{scheme}}}" if model_index == 0 else ""
            lines.append(
                f"{design} & {display_model} & "
                + " & ".join(cell(m, s) for m, s in zip(mean, sd))
                + row_end
            )
        if scheme_index < len(VISITS) - 1:
            lines.append(r"\midrule[\heavyrulewidth]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    TEX_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    audit = {
        "input": str(INPUT),
        "raw_rows": int(len(raw)),
        "selected_rows_before_deduplication": int(len(selected)),
        "duplicate_key_count": len(duplicate_groups),
        "duplicate_rows_identical": duplicate_groups_identical,
        "rows_after_deduplication": int(len(data)),
        "unique_seeds_per_visit_model": 30,
        "sd_definition": "sample standard deviation (ddof=1)",
        "truth_convention": "Scheme A/all truth, matching the supplied table",
        "landmarks": list(LANDMARKS),
        "tex_output": str(TEX_OUTPUT),
        "csv_output": str(CSV_OUTPUT),
    }
    AUDIT_OUTPUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(TEX_OUTPUT.read_text(encoding="utf-8"))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
