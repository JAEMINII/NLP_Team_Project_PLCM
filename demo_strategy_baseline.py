"""Quick, reproducible LEDE strategy demonstration on held-out common sources.

Requires numpy and scikit-learn. Run from this project directory. The source
CSVs are read only; results are written to data_processed/demo_strategy_results.csv.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_processed"
SEED = 20261006
TRAIN_PAIRS_PER_STRATEGY = 2000
VALID_PAIRS_PER_STRATEGY = 500
STRATEGIES = ("ib", "ng", "we", "sc")


def sampled_pairs(path, split, count, seed):
    pairs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == split:
                pairs.setdefault(row["pair_id"], []).append(row)
    complete = [pair for pair in pairs.values() if len(pair) == 2 and {int(row["label"]) for row in pair} == {0, 1}]
    return random.Random(seed).sample(complete, min(count, len(complete)))


def flatten(pairs):
    return [(normalize_for_model(row["text"]), int(row["label"])) for pair in pairs for row in pair]


def normalize_for_model(text):
    """Remove source-format line breaks that otherwise reveal the label."""
    return re.sub(r"\s+", " ", text).strip()


def panel_rows(strategy):
    with (DATA / "strategy_panel.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    human = [row for row in rows if row["label"] == "0"]
    ai = [row for row in rows if row["label"] == "1" and row["strategy"] == strategy]
    assert {row["source_id"] for row in human} == {row["source_id"] for row in ai}
    return human + ai


def main():
    train_pairs = []
    valid_pairs = []
    for index, strategy in enumerate(STRATEGIES):
        path = DATA / "strategies_disjoint" / f"{strategy}_mapped.csv"
        train_pairs.extend(sampled_pairs(path, "train", TRAIN_PAIRS_PER_STRATEGY, SEED + index))
        valid_pairs.extend(sampled_pairs(path, "validation", VALID_PAIRS_PER_STRATEGY, SEED + 100 + index))
    train = flatten(train_pairs)
    valid = flatten(valid_pairs)
    train_texts, train_y = zip(*train)
    valid_texts, valid_y = zip(*valid)
    train_y = np.asarray(train_y)
    valid_y = np.asarray(valid_y)

    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(2, 4), n_features=2**18,
        alternate_sign=False, norm="l2", lowercase=False,
    )
    train_x = vectorizer.transform(train_texts)
    classifier = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, tol=1e-3, random_state=SEED)
    classifier.fit(train_x, train_y)
    valid_scores = classifier.decision_function(vectorizer.transform(valid_texts))
    threshold = float(np.quantile(valid_scores[valid_y == 0], 0.95))

    # A length-only check helps reveal when a strategy looks easy mainly
    # because its articles differ in length from the human originals.
    length_model = LogisticRegression(random_state=SEED)
    length_model.fit(np.log1p([[len(text)] for text in train_texts]), train_y)

    results = []
    predictions = []
    for strategy in STRATEGIES:
        panel = panel_rows(strategy)
        texts = [normalize_for_model(row["text"]) for row in panel]
        labels = np.asarray([int(row["label"]) for row in panel])
        scores = classifier.decision_function(vectorizer.transform(texts))
        length_scores = length_model.decision_function(np.log1p([[len(text)] for text in texts]))
        for row, score, length_score in zip(panel, scores, length_scores):
            predictions.append({
                "source_id": row["source_id"],
                "strategy": strategy,
                "label": row["label"],
                "char_length": len(normalize_for_model(row["text"])),
                "decision_score": round(float(score), 6),
                "predicted_label": int(score > threshold),
                "length_only_score": round(float(length_score), 6),
            })
        results.append({
            "strategy": strategy,
            "panel_pairs": int(sum(labels == 1)),
            "char_ngram_auroc": round(float(roc_auc_score(labels, scores)), 4),
            "ai_recall_at_valid_5pct_human_fpr": round(float(np.mean(scores[labels == 1] > threshold)), 4),
            "panel_human_fpr": round(float(np.mean(scores[labels == 0] > threshold)), 4),
            "length_only_auroc": round(float(roc_auc_score(labels, length_scores)), 4),
            "threshold_from_validation": round(threshold, 6),
            "human_false_positives": int(np.sum(scores[labels == 0] > threshold)),
            "ai_true_positives": int(np.sum(scores[labels == 1] > threshold)),
            "median_human_chars": round(float(np.median([len(text) for text, label in zip(texts, labels) if label == 0])), 1),
            "median_ai_chars": round(float(np.median([len(text) for text, label in zip(texts, labels) if label == 1])), 1),
            "train_pairs_per_strategy": TRAIN_PAIRS_PER_STRATEGY,
            "validation_pairs_per_strategy": VALID_PAIRS_PER_STRATEGY,
        })

    output = DATA / "demo_strategy_results.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    predictions_output = DATA / "demo_strategy_predictions.csv"
    with predictions_output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"Wrote {output}")
    print(f"Wrote {predictions_output}")
    for row in sorted(results, key=lambda row: row["char_ngram_auroc"], reverse=True):
        print(row)


if __name__ == "__main__":
    main()
