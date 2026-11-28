"""Recompute published Week 12 transfer scores without fitting any model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_week12_transfer import RESULTS, best_threshold, metrics, write_json


def close(actual: object, expected: object, name: str) -> None:
    if expected is None or pd.isna(expected):
        if actual is not None and not pd.isna(actual):
            raise AssertionError(f"{name}: expected null, got {actual}")
    elif not np.isclose(float(actual), float(expected), rtol=0, atol=1e-10):
        raise AssertionError(f"{name}: {actual} != {expected}")


def check_metrics(y: np.ndarray, score: np.ndarray, recorded: pd.Series, name: str) -> None:
    calculated = metrics(y, score, float(recorded["threshold"]))
    for key, value in calculated.items():
        close(value, recorded[key], f"{name}/{key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    doc_scores = pd.read_csv(RESULTS / "document_test_scores.csv", dtype={"source_id": str})
    line_scores = pd.read_csv(RESULTS / "line_test_scores.csv", dtype={"source_id": str})
    doc_comparison = pd.read_csv(RESULTS / "document_test_comparison.csv")
    line_comparison = pd.read_csv(RESULTS / "line_test_comparison.csv")
    by_variant = pd.read_csv(RESULTS / "line_test_by_variant.csv")
    doc_grid = pd.read_csv(RESULTS / "document_validation_grid.csv")
    line_grid = pd.read_csv(RESULTS / "line_validation_grid.csv")
    doc_choice = json.loads((RESULTS / "document_selection.json").read_text(encoding="utf-8"))
    line_choice = json.loads((RESULTS / "line_selection.json").read_text(encoding="utf-8"))
    forbidden = {"text", "source_title", "clean_body", "masked_text", "generated_span_text"}
    for name, frame in (("document scores", doc_scores), ("line scores", line_scores),
                        ("lexicon examples", pd.read_csv(RESULTS / "lexicon_word_examples.csv")),
                        ("logistic examples", pd.read_csv(RESULTS / "logistic_word_examples.csv"))):
        if forbidden.intersection(frame.columns):
            raise AssertionError(f"{name} contains article-content columns")
    if len(doc_scores) != 1500 or len(line_scores) != 22718:
        raise AssertionError("Unexpected test score row counts")
    if not doc_scores["source_id"].is_unique or line_scores.duplicated(["source_id", "line_idx"]).any():
        raise AssertionError("Duplicate test score identifier")
    if set(doc_scores["split"]) != {"test"} or set(line_scores["split"]) != {"test"}:
        raise AssertionError("Non-test scores in test outputs")
    if doc_scores.groupby("variant_type").size().to_dict() != {"end": 300, "front": 300, "full": 300, "human": 300, "middle": 300}:
        raise AssertionError("Unexpected document test variant distribution")
    raw = pd.read_csv(data_dir / "plcm_v8_test.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig",
                      usecols=["source_id", "variant_type"])
    expected = raw.set_index("source_id")["variant_type"]
    if set(doc_scores["source_id"]) != set(expected.index):
        raise AssertionError("Document test source IDs differ from original split")
    if not (doc_scores["variant_type"] == doc_scores["source_id"].map(expected)).all():
        raise AssertionError("Document variant labels differ from original split")
    if not (doc_scores["label"] == (doc_scores["variant_type"] != "human").astype(int)).all():
        raise AssertionError("Document labels differ from variant type")
    manifest = pd.read_csv(data_dir / "line_manifest.csv", dtype={"source_id": str},
                           usecols=["source_id", "variant_type", "line_idx", "label", "split", "eligible"])
    original_test = manifest[(manifest["split"] == "test") & (manifest["eligible"])].copy()
    joined = line_scores.merge(original_test, on=["source_id", "variant_type", "line_idx", "split", "label"],
                               how="outer", indicator=True)
    if len(joined) != 22718 or set(joined["_merge"]) != {"both"}:
        raise AssertionError("Line test records differ from original eligible-line manifest")
    y_doc = doc_scores["label"].to_numpy(dtype=int)
    for _, row in doc_comparison.iterrows():
        family = row["family"]
        score = np.ones(len(doc_scores)) if family == "baseline" else doc_scores[f"{family}_score"].to_numpy(dtype=float)
        check_metrics(y_doc, score, row, str(row["experiment_id"]))
        if family != "baseline":
            pred = (score >= row["threshold"]).astype(int)
            if not np.array_equal(pred, doc_scores[f"{family}_pred"].to_numpy(dtype=int)):
                raise AssertionError(f"{family} saved predictions differ from threshold")
    y_line = line_scores["label"].to_numpy(dtype=int)
    line_row = line_comparison.iloc[0]
    check_metrics(y_line, line_scores["score"].to_numpy(dtype=float), line_row, "line overall")
    if not np.array_equal((line_scores["score"].to_numpy() >= line_row["threshold"]).astype(int),
                          line_scores["pred"].to_numpy(dtype=int)):
        raise AssertionError("Saved line predictions differ from threshold")
    for _, row in by_variant.iterrows():
        part = line_scores[line_scores["variant_type"] == row["variant_type"]]
        check_metrics(part["label"].to_numpy(dtype=int), part["score"].to_numpy(dtype=float),
                      row, str(row["variant_type"]))
    lr_grid = doc_grid[doc_grid["family"] == "logistic"].reset_index(drop=True)
    selected_lr = max(lr_grid.to_dict("records"), key=lambda r: (r["macro_f1"], r["auroc"],
                                                               -lr_grid.index[lr_grid["experiment_id"] == r["experiment_id"]][0]))
    if selected_lr["experiment_id"] != doc_choice["logistic"]:
        raise AssertionError("Document logistic choice not based on validation")
    lex_grid = doc_grid[doc_grid["family"] == "lexicon"]
    selected_lex = lex_grid.sort_values(["macro_f1", "auroc"], ascending=False).iloc[0]
    if float(selected_lex["experiment_id"].rsplit("_", 1)[1]) != doc_choice["lexicon_alpha"]:
        raise AssertionError("Document lexicon choice not based on validation")
    line_selected = line_grid.sort_values(["macro_f1", "auroc"], ascending=False).iloc[0]
    if line_selected["experiment_id"] != line_choice["model"]:
        raise AssertionError("Line model choice not based on validation")
    # Verify threshold sweep against a brute-force reference on small cases.
    rng = np.random.default_rng(911)
    for _ in range(30):
        y = rng.integers(0, 2, 21)
        y[0], y[1] = 0, 1
        score = rng.integers(-3, 4, 21).astype(float)
        chosen = best_threshold(y, score)
        candidates = [np.nextafter(score.max(), np.inf), *np.unique(score)]
        brute = max(candidates, key=lambda t: (metrics(y, score, t)["macro_f1"], t))
        if chosen != brute:
            raise AssertionError("Validation threshold search disagrees with brute-force search")
    files = [RESULTS / name for name in ("document_test_scores.csv", "line_test_scores.csv",
                                     "document_validation_grid.csv", "line_validation_grid.csv",
                                     "document_test_comparison.csv", "line_test_comparison.csv")]
    report = {"passed": True, "document_test_articles": len(doc_scores),
              "line_test_eligible_rows": len(line_scores), "test_metrics_recomputed": len(doc_comparison) + 1 + len(by_variant),
              "val_selection_checked": True, "threshold_synthetic_cases": 30,
              "original_test_ids_and_line_labels_checked": True,
              "article_content_columns_absent": True,
              "file_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    write_json(RESULTS / "verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
