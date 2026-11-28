"""Body-free diagnostic tables and a compact comparison figure for slides."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_week12_transfer import RESULTS, metrics, write_csv


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "y1_y2_y3_v1" / "results" / "final_test_comparison.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    doc = pd.read_csv(RESULTS / "document_test_scores.csv", dtype={"source_id": str})
    raw = pd.read_csv(args.data_dir / "plcm_v8_test.csv", dtype=str, keep_default_na=False,
                      encoding="utf-8-sig", usecols=["source_id", "generator_model_id", "quality_status", "source_category"])
    doc = doc.merge(raw, on="source_id", validate="one_to_one")
    chosen = pd.read_csv(RESULTS / "document_test_comparison.csv")
    rows = []
    for family in ("lexicon", "logistic"):
        selection = chosen[chosen["family"] == family].iloc[0]
        threshold = float(selection["threshold"])
        for dimension in ("variant_type", "generator_model_id", "quality_status", "source_category"):
            for value in sorted(doc[dimension].unique()):
                if value in ("human", "") and dimension in ("variant_type", "generator_model_id", "quality_status"):
                    continue
                # Hold the negative comparison set fixed: all 300 human test articles.
                part = doc[(doc["variant_type"] == "human") | (doc[dimension] == value)]
                if part["label"].nunique() < 2:
                    continue
                score = part[f"{family}_score"].to_numpy(dtype=float)
                result = metrics(part["label"].to_numpy(dtype=int), score, threshold)
                rows.append({"model": selection["experiment_id"], "dimension": dimension,
                             "value": value, "n_ai_group": int(((part[dimension] == value) & (part["label"] == 1)).sum()),
                             **result})
    write_csv(RESULTS / "document_test_diagnostics.csv", pd.DataFrame(rows))
    new_doc = chosen.set_index("family")
    new_line = pd.read_csv(RESULTS / "line_test_comparison.csv").iloc[0]
    old = pd.read_csv(OLD)
    old_doc = old[(old["experiment_id"] == "Y1_document")].iloc[0]
    old_line = old[(old["experiment_id"] == "Y1_line")].iloc[0]
    old_ft = old[(old["representation"] == "fasttext_mean")].iloc[0]
    panels = [
        ("Document task | test n=1,500",
         [("Y1 PPL", old_doc), ("Y2 FastText+KNN", old_ft),
          ("W12 lexicon", new_doc.loc["lexicon"]), ("W12 logistic", new_doc.loc["logistic"])]),
        ("Line task | test n=22,718", [("Y1 PPL", old_line), ("W12 logistic", new_line)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), dpi=160)
    for ax, (title, series) in zip(axes, panels, strict=True):
        names = [name for name, _ in series]
        f1 = [float(row["macro_f1"]) for _, row in series]
        auc = [float(row["auroc"]) for _, row in series]
        x = np.arange(len(names))
        width = .36
        b1 = ax.bar(x - width / 2, f1, width, label="Macro-F1", color="#257da8")
        b2 = ax.bar(x + width / 2, auc, width, label="AUROC", color="#8a6bb3")
        ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
        ax.set_xticks(x, names, rotation=16, ha="right")
        ax.set_ylim(0, .82)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Week 12 methods transferred to PLCM AI-authorship labels", fontsize=15, y=.99)
    fig.text(.5, .01, "Same original split; the W12 methods learn human/AI labels from train. Test was not used for selection.",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .04, 1, .94])
    fig.savefig(RESULTS / "week12_vs_y1_y2_test.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved diagnostic table and comparison figure")


if __name__ == "__main__":
    main()
