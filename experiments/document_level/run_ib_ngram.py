"""Train and evaluate the IB-only Korean character n-gram detector.

Requires numpy, scikit-learn, and joblib. Reads ib_mapped.csv without changing it.
Both labels receive exactly the same NFC + whitespace normalization.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data_processed" / "strategies_disjoint" / "ib_mapped.csv"
OUTPUT = ROOT / "data_processed" / "ib_ngram"
SEED = 20261006


def normalize_text(text: str) -> str:
    """Apply one identical rule to human and AI articles."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def load_rows():
    splits = defaultdict(list)
    source_split = {}
    with INPUT.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["strategy"] == "ib"
            assert row["label"] in {"0", "1"}
            assert row["split"] in {"train", "validation", "test"}
            assert row["text"].strip()
            pair_id = row["pair_id"]
            if pair_id in source_split:
                assert source_split[pair_id] == row["split"]
            source_split[pair_id] = row["split"]
            row["normalized_text"] = normalize_text(row["text"])
            assert row["normalized_text"]
            splits[row["split"]].append(row)
    for split, rows in splits.items():
        labels_by_pair = defaultdict(list)
        for row in rows:
            labels_by_pair[row["pair_id"]].append(row["label"])
        assert all(sorted(labels) == ["0", "1"] for labels in labels_by_pair.values())
    return splits


def inputs(rows):
    return [row["normalized_text"] for row in rows], np.asarray([int(row["label"]) for row in rows])


def main():
    splits = load_rows()
    train_texts, train_y = inputs(splits["train"])
    valid_texts, valid_y = inputs(splits["validation"])
    test_texts, test_y = inputs(splits["test"])

    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(2, 4), n_features=2**18,
        alternate_sign=False, norm="l2", lowercase=False,
    )
    classifier = SGDClassifier(
        loss="log_loss", alpha=1e-5, max_iter=20, tol=1e-3,
        random_state=SEED,
    )
    classifier.fit(vectorizer.transform(train_texts), train_y)
    valid_scores = classifier.decision_function(vectorizer.transform(valid_texts))
    threshold = float(np.quantile(valid_scores[valid_y == 0], 0.95))
    test_scores = classifier.decision_function(vectorizer.transform(test_texts))
    predicted = (test_scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, predicted, labels=[0, 1]).ravel()
    length_model = LogisticRegression(random_state=SEED)
    length_model.fit(np.log1p([[len(text)] for text in train_texts]), train_y)
    length_scores = length_model.decision_function(np.log1p([[len(text)] for text in test_texts]))

    metrics = {
        "strategy": "ib",
        "input_csv": INPUT.relative_to(ROOT).as_posix(),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "normalization": "Identical for both labels: Unicode NFC, replace every run of whitespace with one ASCII space, strip ends.",
        "feature_extraction": "Character 2-4 grams, HashingVectorizer 2^18 features, L2 norm, no IDF, no lowercasing.",
        "classifier": "SGDClassifier(loss=log_loss, alpha=1e-5, max_iter=20, tol=1e-3, random_state=20261006)",
        "scikit_learn_version": sklearn.__version__,
        "split_rows": {split: len(splits[split]) for split in ("train", "validation", "test")},
        "split_pairs": {split: len(splits[split]) // 2 for split in ("train", "validation", "test")},
        "threshold_source": "95th percentile of human validation decision scores",
        "threshold": threshold,
        "test_auroc": float(roc_auc_score(test_y, test_scores)),
        "test_average_precision": float(average_precision_score(test_y, test_scores)),
        "test_length_only_auroc": float(roc_auc_score(test_y, length_scores)),
        "test_macro_f1": float(f1_score(test_y, predicted, average="macro")),
        "test_balanced_accuracy": float(balanced_accuracy_score(test_y, predicted)),
        "test_ai_precision": float(precision_score(test_y, predicted)),
        "test_ai_recall": float(recall_score(test_y, predicted)),
        "test_human_false_positive_rate": float(fp / (fp + tn)),
        "test_confusion": {"true_human": int(tn), "human_as_ai": int(fp), "ai_as_human": int(fn), "true_ai": int(tp)},
        "note": "The decision score is not a calibrated probability. This is a held-out-source test within the LEDE/AI-Hub data, not an unseen-generator test.",
    }
    OUTPUT.mkdir(exist_ok=True)
    metrics_path = OUTPUT / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_path = OUTPUT / "test_predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["pair_id", "label", "predicted_label", "decision_score", "ai_model", "normalized_chars"])
        writer.writeheader()
        for row, yhat, score in zip(splits["test"], predicted, test_scores):
            writer.writerow({
                "pair_id": row["pair_id"], "label": row["label"],
                "predicted_label": int(yhat), "decision_score": round(float(score), 6),
                "ai_model": row["ai_model"], "normalized_chars": len(row["normalized_text"]),
            })
    model_path = OUTPUT / "model.joblib"
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier, "threshold": threshold}, model_path)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved {metrics_path}, {predictions_path}, {model_path}")


if __name__ == "__main__":
    main()
