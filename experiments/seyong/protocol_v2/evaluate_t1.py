"""Protocol v2 T1 evaluator for scores in the original CSV line order.

This is a local implementation until the team publishes its common evaluator.
It uses standard tie-aware ROC AUC (sklearn), because ordinal ranking of tied
scores makes AUROC depend on input row order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROTOCOL = REPO / "Protocol.md"
SEED = 20261119
VARIANTS = ("human", "full", "front", "middle", "end")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def line_metadata(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / f"plcm_v8_{split}.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    expected = {"train": 7000, "validation": 1500, "test": 1500}[split]
    if len(raw) != expected or set(raw["source_split"]) != {split} or not raw["source_id"].is_unique:
        raise ValueError(f"Original {split} article split changed")
    rows: list[dict] = []
    for article in raw.to_dict("records"):
        text_lines = article["text"].splitlines()
        labels = json.loads(article["line_labels"])
        unchanged = set(json.loads(article["unchanged_ai_line_indices"]))
        if len(text_lines) != len(labels) or len(labels) != int(article["num_lines"]):
            raise ValueError(f"Line labels changed: {article['source_id']}")
        kind = article["variant_type"]
        if kind not in VARIANTS:
            raise ValueError(f"Unexpected variant: {kind}")
        start = end = None
        if kind in ("front", "middle", "end"):
            start = int(article["mask_start_sentence_idx"])
            end = int(article["mask_end_sentence_idx_exclusive"])
            if end - start != 3 or not 0 <= start < end <= len(labels):
                raise ValueError(f"Invalid partial span: {article['source_id']}")
        for idx, label in enumerate(labels):
            if label not in (0, 1):
                raise ValueError("Nonbinary line label")
            if (kind == "human" and label != 0) or (kind == "full" and label != 1):
                raise ValueError("Variant label mismatch")
            if start is not None and label != int(start <= idx < end):
                raise ValueError("Partial label span mismatch")
            rows.append({"source_id": article["source_id"], "variant_type": kind,
                         "line_idx": idx, "label": int(label), "unchanged": idx in unchanged,
                         "adjacent_human": bool(start is not None and label == 0 and idx in (start - 1, end)),
                         "far_human": bool(start is not None and label == 0 and idx not in (start - 1, end)),
                         "edge_ai": bool(start is not None and label == 1 and idx in (start, end - 1)),
                         "inside_ai": bool(start is not None and label == 1 and start < idx < end - 1)})
    meta = pd.DataFrame.from_records(rows)
    expected_lines = {"train": 107459, "validation": 23000, "test": 23028}[split]
    if len(meta) != expected_lines:
        raise ValueError(f"Original {split} line count changed: {len(meta)}")
    return meta


def order_sha(meta: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in meta.itertuples(index=False):
        digest.update(f"{row.source_id}\t{row.line_idx}\n".encode("utf-8"))
    return digest.hexdigest()


def ai_f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(np.sum((y == 1) & (pred == 1)))
    return 2 * tp / (int(y.sum()) + int(pred.sum())) if int(y.sum()) + int(pred.sum()) else 0.0


def select_threshold(y: np.ndarray, score: np.ndarray) -> dict:
    """Protocol.md: 197 quantiles over 1%..99%, validation AI-line F1."""
    if len(y) != len(score) or len(np.unique(y)) != 2 or not np.isfinite(score).all():
        raise ValueError("Threshold selection requires finite scores and two classes")
    quantiles = np.linspace(0.01, 0.99, 197)
    candidates = np.quantile(score, quantiles)
    best_f1, best_threshold = max((ai_f1(y, score >= value), float(value)) for value in candidates)
    return {"threshold": best_threshold, "validation_ai_f1": float(best_f1),
            "quantile_candidates": len(quantiles), "unique_thresholds": len(np.unique(candidates)),
            "tie_rule": "higher threshold"}


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=np.int8)
    score = np.asarray(score, dtype=float)
    if len(y) != len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid scores")
    pred = (score >= threshold).astype(np.int8)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return {"n": len(y), "n_ai": int(y.sum()), "n_human": int(np.sum(y == 0)),
            "ai_f1": ai_f1(y, pred),
            "auroc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            "ai_precision": tp / (tp + fp) if tp + fp else 0.0,
            "ai_recall": tp / (tp + fn) if tp + fn else 0.0,
            "human_false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def conditional_rate(meta: pd.DataFrame, pred: np.ndarray, key: str, correct_label: int) -> dict:
    mask = meta[key].to_numpy(dtype=bool)
    if not np.all(meta.loc[mask, "label"].to_numpy(dtype=int) == correct_label):
        raise ValueError(f"Boundary group {key} has incorrect labels")
    return {"n": int(mask.sum()), "rate": float(np.mean(pred[mask] == 1)) if mask.any() else None}


def evaluate_arrays(data_dir: Path, val_score: np.ndarray, test_score: np.ndarray,
                    val_meta: pd.DataFrame | None = None, test_meta: pd.DataFrame | None = None) -> dict:
    val_meta = line_metadata(data_dir, "validation") if val_meta is None else val_meta
    test_meta = line_metadata(data_dir, "test") if test_meta is None else test_meta
    yv = val_meta["label"].to_numpy(dtype=np.int8)
    yt = test_meta["label"].to_numpy(dtype=np.int8)
    val_score = np.asarray(val_score, dtype=float)
    test_score = np.asarray(test_score, dtype=float)
    if len(val_score) != len(yv) or len(test_score) != len(yt):
        raise ValueError("Score arrays are not in the original CSV line order/count")
    choice = select_threshold(yv, val_score)
    threshold = choice["threshold"]
    test_pred = test_score >= threshold
    by_type = {}
    for kind in VARIANTS:
        mask = (test_meta["variant_type"] == kind).to_numpy()
        by_type[kind] = metrics(yt[mask], test_score[mask], threshold)
    boundary = {
        "adjacent_human_false_positive_rate": conditional_rate(test_meta, test_pred, "adjacent_human", 0),
        "far_human_false_positive_rate": conditional_rate(test_meta, test_pred, "far_human", 0),
        "ai_span_edge_recall": conditional_rate(test_meta, test_pred, "edge_ai", 1),
        "ai_span_inside_recall": conditional_rate(test_meta, test_pred, "inside_ai", 1),
        "definition": "partial articles only; adjacent human = immediately before/after 3-line mask; edge AI = first/last mask line; inside AI = middle mask line",
    }
    return {"selection": choice, "T1_validation": metrics(yv, val_score, threshold),
            "T1_test": metrics(yt, test_score, threshold), "T1_test_by_variant": by_type,
            "T1_test_boundary": boundary,
            "baseline_all_ai_test_f1": ai_f1(yt, np.ones_like(yt)),
            "T1_order": {"validation_lines": len(yv), "test_lines": len(yt),
                         "validation_source_order_sha256": order_sha(val_meta),
                         "test_source_order_sha256": order_sha(test_meta),
                         "validation_unchanged_ai_evaluated": int(val_meta["unchanged"].sum()),
                         "test_unchanged_ai_evaluated": int(test_meta["unchanged"].sum())},
            "T2": {"status": "pending_team_layout_files", "scores_fabricated": False},
            "D1": {"status": "pending_team_augmented_training_data"},
            "auroc_ties": "sklearn.metrics.roc_auc_score; tied pairs receive half credit",
            "protocol_sha256": sha256(PROTOCOL)}


def evaluate_run(run_dir: Path, data_dir: Path) -> dict:
    val_path = run_dir / "val_scores.npy"
    test_path = run_dir / "test_scores.npy"
    val = np.load(val_path, allow_pickle=False)
    test = np.load(test_path, allow_pickle=False)
    result = evaluate_arrays(data_dir, val, test)
    result["score_file_sha256"] = {val_path.name: sha256(val_path), test_path.name: sha256(test_path)}
    write_json(run_dir / "metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_run(args.run_dir.resolve(), args.data_dir.resolve())
    print(json.dumps({"T1_test": result["T1_test"], "threshold": result["selection"]["threshold"],
                      "T2": result["T2"]["status"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
