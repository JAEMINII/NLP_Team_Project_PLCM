"""Independent checks of Protocol v2 T1 artifacts and tied-score AUROC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from evaluate_t1 import line_metadata, order_sha, sha256, write_json


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def same(a: float | int | None, b: float | int | None, message: str) -> None:
    if a is None or b is None:
        require(a is None and b is None, message)
    else:
        require(bool(np.isclose(a, b, rtol=0, atol=1e-11)), message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    data_dir, run_dir = args.data_dir.resolve(), args.run_dir.resolve()
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    require(report["evaluation_data"] == "T1 original validation/test", "Wrong evaluation data")
    require(report["training_data"] == "D0 original train", "Wrong training data")
    require(result["T2"]["status"] == "pending_team_layout_files", "T2 incorrectly marked complete")
    require(result["D1"]["status"] == "pending_team_augmented_training_data", "D1 incorrectly marked complete")
    require(result["protocol_sha256"] == sha256(run_dir.parents[1] / "Protocol.md"), "Protocol hash changed")
    require(report["protocol_sha256"] == result["protocol_sha256"], "Report/evaluator protocol mismatch")
    checks = {}
    for split, key in (("validation", "T1_validation"), ("test", "T1_test")):
        raw = pd.read_csv(data_dir / f"plcm_v8_{split}.csv", dtype=str, keep_default_na=False,
                          encoding="utf-8-sig", usecols=["source_id", "line_labels", "unchanged_ai_line_indices"])
        labels = np.fromiter((int(value) for entry in raw["line_labels"] for value in json.loads(entry)), dtype=np.int8)
        unchanged = sum(len(json.loads(value)) for value in raw["unchanged_ai_line_indices"])
        path = run_dir / ("val_scores.npy" if split == "validation" else "test_scores.npy")
        score = np.load(path, allow_pickle=False)
        require(score.dtype == np.float64 and score.ndim == 1, f"{split} score type/shape")
        require(len(score) == len(labels) and np.isfinite(score).all(), f"{split} score length/finite")
        require(len(score) == {"validation": 23000, "test": 23028}[split], f"{split} line count")
        require(unchanged == {"validation": 304, "test": 310}[split], f"{split} unchanged line count")
        same(unchanged, result["T1_order"][f"{split}_unchanged_ai_evaluated"], f"{split} excluded from evaluation")
        # A second construction path checks the score order ID+index fingerprint.
        independent_order = []
        for entry in raw.itertuples(index=False):
            independent_order.extend((entry.source_id, i) for i in range(len(json.loads(entry.line_labels))))
        import hashlib
        h = hashlib.sha256()
        for sid, idx in independent_order:
            h.update(f"{sid}\t{idx}\n".encode("utf-8"))
        require(h.hexdigest() == result["T1_order"][f"{split}_source_order_sha256"], f"{split} score order")
        threshold = float(result["selection"]["threshold"])
        prediction = score >= threshold
        observed = result[key]
        same(float(f1_score(labels, prediction, pos_label=1)), observed["ai_f1"], f"{split} F1")
        same(float(roc_auc_score(labels, score)), observed["auroc"], f"{split} AUROC")
        same(int(np.sum((labels == 1) & prediction)), observed["tp"], f"{split} TP")
        same(int(np.sum((labels == 0) & prediction)), observed["fp"], f"{split} FP")
        require(sha256(path) == result["score_file_sha256"][path.name], f"{split} score hash")
        checks[split] = {"lines": len(labels), "ai_lines": int(labels.sum()),
                         "unchanged_ai_lines_in_evaluation": unchanged,
                         "ai_f1": observed["ai_f1"], "auroc": observed["auroc"]}
    val_labels = np.fromiter((int(value) for entry in pd.read_csv(data_dir / "plcm_v8_validation.csv",
                                                               dtype=str, keep_default_na=False,
                                                               encoding="utf-8-sig", usecols=["line_labels"])["line_labels"]
                              for value in json.loads(entry)), dtype=np.int8)
    val_score = np.load(run_dir / "val_scores.npy", allow_pickle=False)
    candidates = np.quantile(val_score, np.linspace(.01, .99, 197))
    best = max((float(f1_score(val_labels, val_score >= candidate, pos_label=1)), float(candidate))
               for candidate in candidates)
    same(best[0], result["selection"]["validation_ai_f1"], "Threshold F1 selection")
    same(best[1], result["selection"]["threshold"], "Threshold value selection")
    require(result["selection"]["quantile_candidates"] == 197, "Wrong candidate count")
    # Standard AUC must give tied human and AI examples half credit and be
    # unaffected by reversing row order. Ordinal ranks would give 0 or 1.
    y_tie = np.array([0, 1]); s_tie = np.array([.5, .5])
    require(roc_auc_score(y_tie, s_tie) == .5 and roc_auc_score(y_tie[::-1], s_tie[::-1]) == .5,
            "Tied-score AUROC is order dependent")
    meta = line_metadata(data_dir, "test")
    require(order_sha(meta) == result["T1_order"]["test_source_order_sha256"], "Test metadata order")
    y = meta["label"].to_numpy(dtype=np.int8)
    s = np.load(run_dir / "test_scores.npy", allow_pickle=False)
    threshold = result["selection"]["threshold"]
    for variant, item in result["T1_test_by_variant"].items():
        mask = meta["variant_type"].eq(variant).to_numpy()
        same(float(f1_score(y[mask], s[mask] >= threshold, pos_label=1, zero_division=0)),
             item["ai_f1"], f"{variant} AI F1")
    audit = {"passed": True, "run": run_dir.name, "splits": checks,
             "validation_threshold_reselected_independently": True,
             "tied_score_auc_order_invariant": True,
             "test_variant_f1_recomputed": 5,
             "T2_D1_not_fabricated": True}
    write_json(run_dir / "verification.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
