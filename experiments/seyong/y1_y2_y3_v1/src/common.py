"""Shared deterministic IO, metrics and variant diagnostics for the full Y run."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SCORES = RESULTS / "scores"
MODELS = ROOT / "models"
SEED = 20261119
SPLITS = ("train", "validation", "test")
VARIANTS = ("human", "full", "front", "middle", "end")
SCORE_FIELDS = ("source_id", "variant_type", "line_idx", "score", "split")
for directory in (DATA, RESULTS, SCORES, MODELS):
    directory.mkdir(parents=True, exist_ok=True)


def stable_hash(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:8], "big")


def identity(value):
    return value


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    stage.replace(path)


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    if columns is not None:
        table = table.loc[:, list(columns)]
    stage = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(stage, index=False, encoding="utf-8-sig", lineterminator="\n")
    stage.replace(path)
    return table


def shared_scores(path, frame, score_column):
    table = frame[["source_id", "variant_type", "line_idx", score_column, "split"]].rename(
        columns={score_column: "score"})
    if not np.isfinite(table["score"].to_numpy(dtype=float)).all():
        raise ValueError("Shared scores must be finite")
    return write_csv(path, table, SCORE_FIELDS)


def metrics(labels, predictions, scores):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not len(labels) or len(predictions) != len(labels) or len(scores) != len(labels):
        raise ValueError("Nonempty aligned observations required")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return {"n": int(len(labels)), "n_human": int((labels == 0).sum()),
            "n_ai": int((labels == 1).sum()),
            "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
            "ai_f1": float(f1_score(labels, predictions, zero_division=0)),
            "auroc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
            "accuracy": float(accuracy_score(labels, predictions)),
            "ai_precision": float(precision_score(labels, predictions, zero_division=0)),
            "ai_recall": float(recall_score(labels, predictions, zero_division=0)),
            "false_positive_rate": fp / (tn + fp) if tn + fp else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def document_variant_metrics(frame, predictions, scores, split):
    predictions = np.asarray(predictions, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(frame) != len(predictions) or len(frame) != len(scores):
        raise ValueError("Diagnostics arrays must align with frame")
    variants = frame["variant_type"].to_numpy()
    labels = (variants != "human").astype(int)
    rows = []
    for variant in VARIANTS:
        mask = variants == variant
        paired = (variants == "human") | mask
        pair_auc = (float(roc_auc_score(labels[paired], scores[paired]))
                    if variant != "human" and len(np.unique(labels[paired])) == 2 else None)
        rows.append({"split": split, "variant_type": variant, "n": int(mask.sum()),
                     "ai_prediction_rate": float(predictions[mask].mean()) if mask.any() else None,
                     "human_false_positive_rate": float(predictions[mask].mean())
                     if variant == "human" and mask.any() else None,
                     "human_vs_variant_auroc": pair_auc})
    return rows


def versions():
    names = ("numpy", "scipy", "pandas", "scikit-learn", "gensim", "konlpy", "JPype1", "matplotlib")
    return {"python": sys.version.split()[0], **{name: importlib.metadata.version(name) for name in names}}
