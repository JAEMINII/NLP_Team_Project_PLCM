"""Repeat the character n-gram demo with Gemini 3.1 Flash held out."""

import csv
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

from demo_strategy_baseline import DATA, SEED, STRATEGIES, normalize_for_model, panel_rows


HOLDOUT_MODEL = "Gemini_3.1_Flash"


def sample_pairs(strategy, split, count, seed):
    path = DATA / "strategies_disjoint" / f"{strategy}_mapped.csv"
    pairs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == split and row["ai_model"] != HOLDOUT_MODEL:
                pairs.setdefault(row["pair_id"], []).append(row)
    complete = [pair for pair in pairs.values() if len(pair) == 2 and {row["label"] for row in pair} == {"0", "1"}]
    return random.Random(seed).sample(complete, min(count, len(complete)))


def flatten(pairs):
    return [(normalize_for_model(row["text"]), int(row["label"])) for pair in pairs for row in pair]


def main():
    train_pairs = []
    valid_pairs = []
    for i, strategy in enumerate(STRATEGIES):
        train_pairs += sample_pairs(strategy, "train", 2000, SEED + i)
        valid_pairs += sample_pairs(strategy, "validation", 500, SEED + 100 + i)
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
    classifier = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, tol=1e-3, random_state=SEED)
    classifier.fit(vectorizer.transform(train_texts), train_y)
    valid_scores = classifier.decision_function(vectorizer.transform(valid_texts))
    threshold = float(np.quantile(valid_scores[valid_y == 0], 0.95))

    results = []
    for strategy in STRATEGIES:
        rows = panel_rows(strategy)
        texts = [normalize_for_model(row["text"]) for row in rows]
        labels = np.asarray([int(row["label"]) for row in rows])
        scores = classifier.decision_function(vectorizer.transform(texts))
        human_by_id = {row["source_id"]: len(normalize_for_model(row["text"])) for row in rows if row["label"] == "0"}
        matched_ids = {
            row["source_id"] for row in rows if row["label"] == "1"
            and 0.8 <= len(normalize_for_model(row["text"])) / human_by_id[row["source_id"]] <= 1.2
        }
        matched_mask = np.asarray([row["source_id"] in matched_ids for row in rows])
        results.append({
            "strategy": strategy,
            "held_out_generator": HOLDOUT_MODEL,
            "panel_pairs": int(sum(labels == 1)),
            "auroc": round(float(roc_auc_score(labels, scores)), 4),
            "ai_recall": round(float(np.mean(scores[labels == 1] > threshold)), 4),
            "human_fpr": round(float(np.mean(scores[labels == 0] > threshold)), 4),
            "length_matched_pairs": len(matched_ids),
            "length_matched_auroc": round(float(roc_auc_score(labels[matched_mask], scores[matched_mask])), 4) if matched_ids else "",
            "threshold": round(threshold, 6),
        })
    output = DATA / "demo_unseen_generator_results.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {output}")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
