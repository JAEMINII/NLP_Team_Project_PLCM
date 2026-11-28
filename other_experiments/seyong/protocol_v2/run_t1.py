"""Refit Seyong line methods for Protocol v2 T1 without changing v1 artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNS = REPO / "PLCM_runs"
sys.path.insert(0, str(HERE.parent / "week12_transfer"))
sys.path.insert(0, str(HERE.parent / "y1_y2_y3_v1" / "src"))
from run_week12_transfer import SEP, vectorizer  # noqa: E402
from perplexity import BigramLanguageModel  # noqa: E402
from evaluate_t1 import (SEED, evaluate_run, metrics, select_threshold,
                         sha256, write_json)  # noqa: E402


def save_npy(path: Path, value: np.ndarray) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, np.asarray(value, dtype=np.float64), allow_pickle=False)
    tmp.replace(path)


def cached_tokens(data_dir: Path) -> tuple[dict[str, dict], dict]:
    """Read the old Okt cache by article and text hash, preserving split CSV order."""
    cache_path = data_dir / "okt_tokens.sqlite3"
    connection = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    keys = connection.execute("SELECT tokenizer_key,COUNT(*) FROM tokens GROUP BY tokenizer_key").fetchall()
    if len(keys) != 1 or keys[0][1] != 10000:
        raise ValueError("Expected completed 10,000-article Okt cache")
    key = keys[0][0]
    outputs = {}
    hashes = {}
    try:
        for split, expected_articles, expected_lines in (("train", 7000, 107459),
                                                        ("validation", 1500, 23000),
                                                        ("test", 1500, 23028)):
            path = data_dir / f"plcm_v8_{split}.csv"
            raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            if len(raw) != expected_articles or set(raw["source_split"]) != {split}:
                raise ValueError(f"{split} article split changed")
            hashes[path.name] = sha256(path)
            line_strings, labels, eligible, human_docs = [], [], [], []
            for i, row in enumerate(raw.to_dict("records"), 1):
                source_id = row["source_id"]
                text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
                found = connection.execute(
                    "SELECT line_tokens_json FROM tokens WHERE tokenizer_key=? AND source_id=? AND text_sha256=?",
                    (key, source_id, text_hash),
                ).fetchone()
                if found is None:
                    raise ValueError(f"Missing source-hash-matched Okt tokens: {source_id}")
                token_lines = json.loads(found[0])
                text_lines = row["text"].splitlines()
                y = json.loads(row["line_labels"])
                unchanged = set(json.loads(row["unchanged_ai_line_indices"]))
                if len(token_lines) != len(text_lines) or len(y) != len(text_lines):
                    raise ValueError(f"Token/line mismatch: {source_id}")
                if row["variant_type"] == "human" and split == "train":
                    human_docs.append([token for line in token_lines for token in line])
                for j, (tokens, label) in enumerate(zip(token_lines, y, strict=True)):
                    if SEP in "".join(tokens):
                        raise ValueError("Reserved token separator in cached Okt tokens")
                    line_strings.append(SEP.join(tokens))
                    labels.append(int(label))
                    eligible.append(j not in unchanged)
                if i % 2000 == 0:
                    print(f"Cached Okt {split}: {i}/{len(raw)} articles", flush=True)
            if len(line_strings) != expected_lines:
                raise ValueError(f"{split} line count changed: {len(line_strings)}")
            outputs[split] = {"tokens": line_strings, "labels": np.asarray(labels, dtype=np.int8),
                              "eligible_train": np.asarray(eligible, dtype=bool),
                              "human_docs": human_docs}
    finally:
        connection.close()
    if len(outputs["train"]["human_docs"]) != 1400:
        raise ValueError("Expected 1,400 train-human articles for Y1")
    if int(outputs["train"]["eligible_train"].sum()) != 106211:
        raise ValueError("Expected 106,211 train-eligible lines")
    return outputs, {"csv_sha256": hashes, "okt_cache_key": key,
                     "train_lines": 107459, "train_lines_used": 106211,
                     "train_unchanged_ai_lines_excluded": 1248,
                     "validation_lines_scored": 23000, "test_lines_scored": 23028}


def train_week12(data: dict, run_dir: Path) -> dict:
    train = data["train"]
    take = train["eligible_train"]
    texts = [value for value, keep in zip(train["tokens"], take, strict=True) if keep]
    labels = train["labels"][take]
    validation = data["validation"]
    candidates = []
    fitted = []
    for ngram in ((1, 1), (1, 2)):
        print(f"Protocol v2 Week12 line model {ngram}: fitting", flush=True)
        t0 = time.perf_counter()
        vec = vectorizer(ngram, min_df=5, max_features=200000)
        x_train = vec.fit_transform(texts)
        model = LogisticRegression(solver="liblinear", C=1.0, class_weight="balanced",
                                   max_iter=2000, random_state=SEED).fit(x_train, labels)
        fit_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        score_val = model.decision_function(vec.transform(validation["tokens"]))
        val_seconds = time.perf_counter() - t1
        selected = select_threshold(validation["labels"], score_val)
        val_metrics = metrics(validation["labels"], score_val, selected["threshold"])
        row = {"ngram_range": list(ngram), "n_features": int(x_train.shape[1]),
               "fit_seconds": fit_seconds, "validation_infer_seconds": val_seconds,
               "validation_ai_f1": val_metrics["ai_f1"], "validation_auroc": val_metrics["auroc"],
               "threshold": selected["threshold"]}
        candidates.append(row)
        fitted.append((vec, model, score_val))
        print(f"Validation AI F1={row['validation_ai_f1']:.4f}, AUROC={row['validation_auroc']:.4f}", flush=True)
        del x_train
    winner = max(range(len(candidates)), key=lambda i: (candidates[i]["validation_ai_f1"],
                                                        candidates[i]["validation_auroc"], -i))
    write_json(run_dir / "validation_selection.json", {"candidates": candidates, "selected_index": winner,
                                                       "selection_metric": "validation AI-line F1, then AUROC, then simpler ngram"})
    vec, model, val_score = fitted[winner]
    save_npy(run_dir / "val_scores.npy", val_score)
    print(f"Selected ngram={candidates[winner]['ngram_range']}; T1 validation score saved", flush=True)
    t2 = time.perf_counter()
    test_score = model.decision_function(vec.transform(data["test"]["tokens"]))
    test_seconds = time.perf_counter() - t2
    save_npy(run_dir / "test_scores.npy", test_score)
    return {"method": "Week12 supervised Okt count logistic regression", "selected": candidates[winner],
            "predefined_candidates": ["morphology unigram", "morphology unigram+bigram"],
            "train_rows_used": len(texts), "test_infer_seconds": test_seconds,
            "score": "raw logistic decision function; larger means AI-like",
            "input": "one line only; no neighbor, position, mask, generator or quality features",
            "supervision": "human/AI line labels; class_weight=balanced", "max_input_length": "all Okt tokens in one line"}


def train_y1(data: dict, run_dir: Path) -> dict:
    print("Protocol v2 Y1 human-only bigram: fitting", flush=True)
    t0 = time.perf_counter()
    lm = BigramLanguageModel().fit(data["train"]["human_docs"])
    fit_seconds = time.perf_counter() - t0
    scores = {}
    durations = {}
    for split in ("validation", "test"):
        if split == "test":
            # Persist the validation-selected threshold before touching test.
            choice = select_threshold(data["validation"]["labels"], scores["validation"])
            write_json(run_dir / "validation_selection.json", {
                "selection_metric": "validation AI-line F1", "score_direction": "lower PPL means AI; fixed v1 hypothesis",
                "validation_threshold": choice})
            save_npy(run_dir / "val_scores.npy", scores["validation"])
            print("Y1 validation threshold saved; scoring T1 test", flush=True)
        start = time.perf_counter()
        scores[split] = np.asarray([lm.score(line.split(SEP))["ai_score"]
                                    for line in data[split]["tokens"]], dtype=np.float64)
        durations[split] = time.perf_counter() - start
    save_npy(run_dir / "test_scores.npy", scores["test"])
    return {"method": "Y1 train-human-only add-1 bigram LM", "train_human_articles": len(data["train"]["human_docs"]),
            "fit_seconds": fit_seconds, "validation_infer_seconds": durations["validation"],
            "test_infer_seconds": durations["test"],
            "score": "-mean_NLL; higher means lower PPL and more AI-like under fixed original direction",
            "input": "one line scored with own BOS/EOS; article-trained human LM; no neighboring line or position",
            "supervision": "human train articles only", "max_input_length": "all Okt tokens in one line"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("week12_logistic", "y1_bigram"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    run_dir = RUNS / f"seyong-{args.method}_line_D0_s{SEED}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    data, provenance = cached_tokens(data_dir)
    trained = train_week12(data, run_dir) if args.method == "week12_logistic" else train_y1(data, run_dir)
    report = {"run_name": run_dir.name, "seed": SEED, "training_data": "D0 original train",
              "evaluation_data": "T1 original validation/test", "T2_status": "not_run_missing_team_layout_set",
              "D1_status": "not_run_missing_team_augmented_data", "cpu_only": True, "gpu": "none",
              "model_file_saved": False, "test_reuse_caveat": "retrospective T1 re-evaluation; this test split was inspected in earlier experiments",
              "protocol_sha256": sha256(REPO / "Protocol.md"), "provenance": provenance, **trained}
    write_json(run_dir / "report.json", report)
    result = evaluate_run(run_dir, data_dir)
    print(json.dumps({"run": run_dir.name, "test_ai_f1": result["T1_test"]["ai_f1"],
                      "test_auroc": result["T1_test"]["auroc"],
                      "human_article_fpr": result["T1_test_by_variant"]["human"]["human_false_positive_rate"]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
