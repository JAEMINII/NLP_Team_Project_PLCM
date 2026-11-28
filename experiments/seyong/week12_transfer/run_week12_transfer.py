"""Week 12 lexicon/ML methods transferred to PLCM authorship labels.

The supplied notebooks classify English hotel-review sentiment. This experiment
uses their corpus-derived lexicon and supervised unigram/bigram ideas, but fits
them only on PLCM train labels (human=0, AI intervention=1). It never treats
sentiment polarity as an authorship label or exposes article text in outputs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB


SEED = 20261119
SPLITS = ("train", "validation", "test")
SEP = "\u241f"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig", lineterminator="\n")
    tmp.replace(path)


def split_tokens(value: str) -> list[str]:
    return value.split(SEP)


def vectorizer(ngram_range: tuple[int, int], min_df: int, max_features: int | None = None) -> CountVectorizer:
    return CountVectorizer(analyzer="word", tokenizer=split_tokens, preprocessor=None,
                           token_pattern=None, lowercase=False, ngram_range=ngram_range,
                           min_df=min_df, max_features=max_features)


def load_cached(data_dir: Path, include_lines: bool) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    csv_path = data_dir / "plcm_v8_all.csv"
    cache_path = data_dir / "okt_tokens.sqlite3"
    if not csv_path.is_file() or not cache_path.is_file():
        raise FileNotFoundError("Need the original 10,000-row CSV and completed Okt SQLite cache")
    articles = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(articles) != 10000 or articles["source_id"].duplicated().any():
        raise ValueError("Unexpected article count or duplicate source_id")
    if set(articles["source_split"]) != set(SPLITS):
        raise ValueError("Unexpected split labels")
    if articles.groupby("source_split").size().to_dict() != {"train": 7000, "validation": 1500, "test": 1500}:
        raise ValueError("Original split sizes changed")
    conn = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    keys = conn.execute("SELECT tokenizer_key,COUNT(*) FROM tokens GROUP BY tokenizer_key").fetchall()
    if len(keys) != 1 or keys[0][1] != 10000:
        raise ValueError("Okt cache must contain exactly the original 10,000 articles under one key")
    key = keys[0][0]
    documents: list[str] = []
    line_records: list[dict] = []
    try:
        for i, row in enumerate(articles.to_dict("records"), 1):
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            found = conn.execute(
                "SELECT line_tokens_json FROM tokens WHERE tokenizer_key=? AND source_id=? AND text_sha256=?",
                (key, row["source_id"], text_hash),
            ).fetchone()
            if found is None:
                raise ValueError(f"Missing cached tokenization: {row['source_id']}")
            token_lines = json.loads(found[0])
            texts = row["text"].splitlines()
            labels = json.loads(row["line_labels"])
            unchanged = set(json.loads(row["unchanged_ai_line_indices"]))
            if len(token_lines) != len(texts) or len(labels) != len(texts):
                raise ValueError(f"Token/line alignment failed: {row['source_id']}")
            if any(SEP in token for line in token_lines for token in line):
                raise ValueError("Reserved token separator occurred in cached tokens")
            documents.append(SEP.join(token for line in token_lines for token in line))
            if include_lines:
                for line_idx, (tokens, label) in enumerate(zip(token_lines, labels, strict=True)):
                    if line_idx not in unchanged:
                        line_records.append({"source_id": row["source_id"],
                                             "variant_type": row["variant_type"],
                                             "line_idx": line_idx, "split": row["source_split"],
                                             "label": int(label), "tokens": SEP.join(tokens)})
            if i % 2000 == 0:
                print(f"Loaded cached Okt tokens {i}/10000", flush=True)
    finally:
        conn.close()
    doc = articles[["source_id", "source_split", "variant_type", "quality_status"]].copy()
    doc["label"] = (doc["variant_type"] != "human").astype(int)
    doc["tokens"] = documents
    doc = doc.rename(columns={"source_split": "split"})
    line = pd.DataFrame.from_records(line_records) if include_lines else None
    checks = {"articles": len(doc), "source_ids_unique": bool(doc["source_id"].is_unique),
              "split_counts": doc.groupby("split").size().to_dict(),
              "variant_counts": doc.groupby("variant_type").size().to_dict(),
              "eligible_lines": len(line) if line is not None else None,
              "input_csv_sha256": digest(csv_path), "token_cache_key": key,
              "tokenizer": "cached Okt.pos; norm=False, stem=False, all POS; punctuation retained"}
    if line is not None and len(line) != 151625:
        raise ValueError("Expected 151,625 eligible lines")
    return doc, line, checks


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int8)
    pred = (np.asarray(score) >= threshold).astype(np.int8)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return {"n": len(y), "n_human": int(np.sum(y == 0)), "n_ai": int(np.sum(y == 1)),
            "threshold": float(threshold), "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "ai_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
            "auroc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            "accuracy": float(np.mean(y == pred)), "human_false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "ai_recall": tp / (tp + fn) if tp + fn else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def best_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Exact validation Macro-F1 sweep; tie goes to higher threshold."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(score, dtype=float)
    if len(y) == 0 or len(np.unique(y)) != 2 or not np.isfinite(s).all():
        raise ValueError("Threshold selection requires finite scores and both validation classes")
    order = np.argsort(-s, kind="mergesort")
    sorted_s, sorted_y = s[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_s) != 0), len(s) - 1]
    tp = np.r_[0, np.cumsum(sorted_y)[ends]]
    fp = np.r_[0, (ends + 1) - np.cumsum(sorted_y)[ends]]
    fn = int(np.sum(y)) - tp
    tn = int(np.sum(y == 0)) - fp
    denom_ai = 2 * tp + fp + fn
    denom_human = 2 * tn + fp + fn
    f_ai = np.divide(2 * tp, denom_ai, out=np.zeros_like(tp, dtype=float), where=denom_ai != 0)
    f_human = np.divide(2 * tn, denom_human, out=np.zeros_like(tn, dtype=float), where=denom_human != 0)
    quality = (f_ai + f_human) / 2
    candidates = np.r_[np.nextafter(sorted_s[0], math.inf), sorted_s[ends]]
    winning = np.flatnonzero(np.isclose(quality, quality.max(), rtol=0, atol=1e-12))
    return float(np.max(candidates[winning]))


def _word_stats(x_train, labels: np.ndarray) -> pd.DataFrame:
    """Week 12's corpus-lexicon Welch test adapted to a binary AI label."""
    binary = x_train.copy()
    binary.data[:] = 1
    n = len(labels)
    n_with = np.asarray(binary.sum(axis=0)).ravel().astype(float)
    n_without = n - n_with
    y = labels.astype(float)
    sum_with = np.asarray(binary.T @ y).ravel()
    sum_without = y.sum() - sum_with
    mean_with = np.divide(sum_with, n_with, out=np.zeros_like(sum_with), where=n_with > 0)
    mean_without = np.divide(sum_without, n_without, out=np.full_like(sum_without, y.mean()), where=n_without > 0)
    var_with = np.divide(sum_with - n_with * mean_with ** 2, n_with - 1,
                         out=np.zeros_like(sum_with), where=n_with > 1)
    var_without = np.divide(sum_without - n_without * mean_without ** 2, n_without - 1,
                            out=np.zeros_like(sum_without), where=n_without > 1)
    var_with, var_without = np.maximum(0, var_with), np.maximum(0, var_without)
    a = np.divide(var_with, n_with, out=np.zeros_like(var_with), where=n_with > 0)
    b = np.divide(var_without, n_without, out=np.zeros_like(var_without), where=n_without > 0)
    se = np.sqrt(a + b)
    t = np.divide(mean_with - mean_without, se, out=np.zeros_like(se), where=se > 0)
    df_denom = a ** 2 / (n_with - 1) + b ** 2 / (n_without - 1)
    dof = np.divide((a + b) ** 2, df_denom, out=np.full_like(se, np.inf), where=df_denom > 0)
    p = 2 * stats.t.sf(np.abs(t), dof)
    p[(n_without < 2) | (n_with < 2) | ~np.isfinite(p)] = 1
    return pd.DataFrame({"doc_frequency": n_with.astype(int), "ai_rate_with_word": mean_with,
                         "ai_rate_without_word": mean_without, "difference": mean_with - mean_without,
                         "welch_t": t, "p_value": p})


def _lexicon_score(x, ai_mask: np.ndarray, human_mask: np.ndarray) -> np.ndarray:
    binary = x.copy()
    binary.data[:] = 1
    return np.asarray(binary[:, ai_mask].sum(axis=1) - binary[:, human_mask].sum(axis=1)).ravel().astype(float)


def run_documents(doc: pd.DataFrame) -> dict:
    print("Week12 document stage: train-only corpus lexicon, NB, logistic regression", flush=True)
    train, val, test = (doc[doc["split"] == split].reset_index(drop=True) for split in SPLITS)
    ytr, yv, yt = (part["label"].to_numpy(dtype=np.int8) for part in (train, val, test))
    uni = vectorizer((1, 1), min_df=2)
    xu_tr = uni.fit_transform(train["tokens"])
    xu_val = uni.transform(val["tokens"])
    words = uni.get_feature_names_out()
    print(f"Document unigram features: {len(words)}", flush=True)
    # The lecture uses min_df=20 for its corpus dictionary. Fit a separate
    # train-only vocabulary so that this exact minimum is retained.
    lex_vec = vectorizer((1, 1), min_df=20)
    xl_tr = lex_vec.fit_transform(train["tokens"])
    xl_val = lex_vec.transform(val["tokens"])
    word_table = _word_stats(xl_tr, ytr)
    word_table.insert(0, "token", lex_vec.get_feature_names_out())
    candidates: list[dict] = []
    lex_fits = {}
    for alpha in (0.05, 0.001):
        ai_mask = (word_table["p_value"].to_numpy() < alpha) & (word_table["difference"].to_numpy() > 0)
        human_mask = (word_table["p_value"].to_numpy() < alpha) & (word_table["difference"].to_numpy() < 0)
        score = _lexicon_score(xl_val, ai_mask, human_mask)
        threshold = best_threshold(yv, score)
        row = {"experiment_id": f"W12_lexicon_alpha_{alpha:g}", "family": "lexicon",
               "ngram_range": "1", "class_weight": "none", "n_features": int(ai_mask.sum() + human_mask.sum()),
               "n_ai_words": int(ai_mask.sum()), "n_human_words": int(human_mask.sum()),
               "selection_split": "validation", **metrics(yv, score, threshold)}
        candidates.append(row)
        lex_fits[alpha] = {"ai": ai_mask, "human": human_mask, "threshold": threshold, "val": row}
        print(f"Lexicon alpha={alpha}: {row['n_features']} words, val Macro-F1={row['macro_f1']:.4f}", flush=True)
    best_alpha = max(lex_fits, key=lambda a: (lex_fits[a]["val"]["macro_f1"],
                                              lex_fits[a]["val"]["auroc"], -a))
    nb = MultinomialNB(alpha=1.0).fit(xu_tr, ytr)
    nb_val_score = nb.predict_log_proba(xu_val)[:, 1]
    nb_threshold = best_threshold(yv, nb_val_score)
    candidates.append({"experiment_id": "W12_multinomial_nb_unigram", "family": "naive_bayes",
                       "ngram_range": "1", "class_weight": "none", "n_features": len(words),
                       "selection_split": "validation", **metrics(yv, nb_val_score, nb_threshold)})
    lr_fits: list[dict] = []
    for ngram, vec, xtr, xv in [((1, 1), uni, xu_tr, xu_val), ((1, 2), None, None, None)]:
        if vec is None:
            vec = vectorizer((1, 2), min_df=2)
            xtr = vec.fit_transform(train["tokens"])
            xv = vec.transform(val["tokens"])
            print(f"Document unigram+bigram features: {xtr.shape[1]}", flush=True)
        for weight in (None, "balanced"):
            model = LogisticRegression(solver="liblinear", C=1.0, class_weight=weight,
                                       max_iter=2000, random_state=SEED).fit(xtr, ytr)
            score = model.decision_function(xv)
            threshold = best_threshold(yv, score)
            name = f"W12_logistic_{ngram[0]}_{ngram[1]}_{weight or 'unweighted'}"
            row = {"experiment_id": name, "family": "logistic", "ngram_range": str(ngram),
                   "class_weight": weight or "none", "n_features": xtr.shape[1],
                   "selection_split": "validation", **metrics(yv, score, threshold)}
            candidates.append(row)
            lr_fits.append({"model": model, "vectorizer": vec, "threshold": threshold, "val": row})
            print(f"{name}: val Macro-F1={row['macro_f1']:.4f}, AUROC={row['auroc']:.4f}", flush=True)
        if ngram == (1, 2):
            del xtr, xv
            gc.collect()
    winner = max(enumerate(lr_fits), key=lambda pair: (pair[1]["val"]["macro_f1"],
                                                       pair[1]["val"]["auroc"], -pair[0]))[1]
    write_csv(RESULTS / "document_validation_grid.csv", pd.DataFrame(candidates))
    selection = {"lexicon_alpha": best_alpha, "logistic": winner["val"]["experiment_id"],
                 "criterion": "validation Macro-F1, then AUROC, then earlier predefined candidate",
                 "test_evaluated_after_selection": True}
    write_json(RESULTS / "document_selection.json", selection)
    print(f"Document selection saved: lexicon alpha={best_alpha}; logistic={selection['logistic']}", flush=True)
    # Only now transform and evaluate the fixed Test split.
    xl_test = lex_vec.transform(test["tokens"])
    xu_test = uni.transform(test["tokens"])
    lex = lex_fits[best_alpha]
    score_lex = _lexicon_score(xl_test, lex["ai"], lex["human"])
    score_nb = nb.predict_log_proba(xu_test)[:, 1]
    score_lr = winner["model"].decision_function(winner["vectorizer"].transform(test["tokens"]))
    test_rows = [
        {"experiment_id": "always_ai", "family": "baseline", "ngram_range": "none", "class_weight": "none",
         "n_features": 0, **metrics(yt, np.ones(len(yt)), 0.5)},
        {"experiment_id": lex["val"]["experiment_id"], "family": "lexicon", "ngram_range": "1",
         "class_weight": "none", "n_features": lex["val"]["n_features"], **metrics(yt, score_lex, lex["threshold"])},
        {"experiment_id": "W12_multinomial_nb_unigram", "family": "naive_bayes", "ngram_range": "1",
         "class_weight": "none", "n_features": len(words), **metrics(yt, score_nb, nb_threshold)},
        {"experiment_id": winner["val"]["experiment_id"], "family": "logistic",
         "ngram_range": winner["val"]["ngram_range"], "class_weight": winner["val"]["class_weight"],
         "n_features": winner["val"]["n_features"], **metrics(yt, score_lr, winner["threshold"])},
    ]
    write_csv(RESULTS / "document_test_comparison.csv", pd.DataFrame(test_rows))
    prediction = test[["source_id", "variant_type", "split", "label"]].copy()
    for name, score, threshold in (("lexicon", score_lex, lex["threshold"]),
                                   ("naive_bayes", score_nb, nb_threshold),
                                   ("logistic", score_lr, winner["threshold"])):
        prediction[f"{name}_score"] = score
        prediction[f"{name}_pred"] = (score >= threshold).astype(int)
    write_csv(RESULTS / "document_test_scores.csv", prediction)
    selected_words = word_table.loc[lex["ai"] | lex["human"]].copy()
    selected_words["direction"] = np.where(selected_words["difference"] > 0, "AI", "human")
    selected_words = pd.concat((selected_words.nlargest(20, "welch_t"),
                                selected_words.nsmallest(20, "welch_t"))).drop_duplicates("token")
    write_csv(RESULTS / "lexicon_word_examples.csv", selected_words)
    terms = winner["vectorizer"].get_feature_names_out()
    weights = winner["model"].coef_[0]
    top = np.r_[np.argsort(weights)[:20], np.argsort(weights)[-20:][::-1]]
    write_csv(RESULTS / "logistic_word_examples.csv", pd.DataFrame({
        "feature": terms[top], "weight": weights[top],
        "direction": np.where(weights[top] > 0, "AI", "human")}))
    summary = {"selection": selection, "validation": [x for x in candidates if x["experiment_id"] in
                 {lex["val"]["experiment_id"], "W12_multinomial_nb_unigram", winner["val"]["experiment_id"]}],
               "test": test_rows, "train_count": len(train), "validation_count": len(val), "test_count": len(test)}
    write_json(RESULTS / "document_summary.json", summary)
    return summary


def run_lines(line: pd.DataFrame) -> dict:
    print("Week12 line stage: balanced logistic unigram vs unigram+bigram", flush=True)
    train, val, test = (line[line["split"] == split].reset_index(drop=True) for split in SPLITS)
    ytr, yv, yt = (part["label"].to_numpy(dtype=np.int8) for part in (train, val, test))
    candidates: list[dict] = []
    fitted: list[dict] = []
    for ngram in ((1, 1), (1, 2)):
        vec = vectorizer(ngram, min_df=5, max_features=200000)
        xtr = vec.fit_transform(train["tokens"])
        xv = vec.transform(val["tokens"])
        model = LogisticRegression(solver="liblinear", C=1.0, class_weight="balanced",
                                   max_iter=2000, random_state=SEED).fit(xtr, ytr)
        score = model.decision_function(xv)
        threshold = best_threshold(yv, score)
        name = f"W12_line_logistic_{ngram[0]}_{ngram[1]}_balanced"
        row = {"experiment_id": name, "family": "logistic", "ngram_range": str(ngram),
               "class_weight": "balanced", "n_features": xtr.shape[1],
               "selection_split": "validation", **metrics(yv, score, threshold)}
        candidates.append(row)
        fitted.append({"model": model, "vectorizer": vec, "threshold": threshold, "val": row})
        print(f"{name}: {xtr.shape[1]} features, val Macro-F1={row['macro_f1']:.4f}, AUROC={row['auroc']:.4f}", flush=True)
        del xtr, xv
        gc.collect()
    winner = max(enumerate(fitted), key=lambda pair: (pair[1]["val"]["macro_f1"],
                                                     pair[1]["val"]["auroc"], -pair[0]))[1]
    write_csv(RESULTS / "line_validation_grid.csv", pd.DataFrame(candidates))
    selection = {"model": winner["val"]["experiment_id"],
                 "criterion": "validation Macro-F1, then AUROC, then unigram preference",
                 "test_evaluated_after_selection": True,
                 "excluded_unchanged_ai_lines": True}
    write_json(RESULTS / "line_selection.json", selection)
    print(f"Line selection saved: {selection['model']}", flush=True)
    score = winner["model"].decision_function(winner["vectorizer"].transform(test["tokens"]))
    overall = {"experiment_id": selection["model"], "split": "test", **metrics(yt, score, winner["threshold"])}
    by_variant = []
    for variant in ("human", "full", "front", "middle", "end"):
        mask = (test["variant_type"] == variant).to_numpy()
        by_variant.append({"experiment_id": selection["model"], "variant_type": variant,
                           "split": "test", **metrics(yt[mask], score[mask], winner["threshold"])})
    write_csv(RESULTS / "line_test_comparison.csv", pd.DataFrame([overall]))
    write_csv(RESULTS / "line_test_by_variant.csv", pd.DataFrame(by_variant))
    prediction = test[["source_id", "variant_type", "line_idx", "split", "label"]].copy()
    prediction["score"] = score
    prediction["pred"] = (score >= winner["threshold"]).astype(int)
    write_csv(RESULTS / "line_test_scores.csv", prediction)
    summary = {"selection": selection, "validation": candidates, "test": overall,
               "test_by_variant": by_variant, "train_count": len(train),
               "validation_count": len(val), "test_count": len(test)}
    write_json(RESULTS / "line_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("documents", "lines", "all"), default="all")
    parser.add_argument("--reference-dir", type=Path, default=None,
                        help="Directory containing the three supplied Week 12 files; hashes only")
    args = parser.parse_args()
    np.random.seed(SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    reference = {}
    if args.reference_dir is not None:
        for name in ("01_lexicon_based_sentiment.ipynb", "02_ml_based_sentiment.ipynb",
                     "[Week 12] Sentiment Analysis - Code Practice.pdf"):
            path = args.reference_dir / name
            if not path.is_file():
                raise FileNotFoundError(path)
            reference[name] = digest(path)
    protocol = {"purpose": "Transfer Week 12 corpus lexicon and supervised text-classification methods to PLCM AI authorship labels",
                "not_sentiment_classification": True,
                "source_file_hashes": reference,
                "seed": SEED, "training": "train only; cached Okt tokens", "selection": "validation Macro-F1 then AUROC",
                "test_policy": "fixed candidates and validation thresholds before any test evaluation",
                "lexicon": "train-label Welch t-test per unigram, min_df=20, alpha candidates 0.05 and 0.001; unique-word equal votes",
                "document_models": "MultinomialNB alpha=1 unigram and LogisticRegression C=1 uni/uni+bi x unweighted/balanced; min_df=2",
                "line_models": "LogisticRegression C=1 balanced uni/uni+bi; min_df=5, max_features=200000",
                "line_policy": "0-based original indices; exclude unchanged AI lines; never use mask position as a feature",
                "quality_policy": "retain original pass and review_needed; do not use quality as a feature",
                "unsupported_week12_methods": "English opinion lexicon, rating regression and sentiment seed-word propagation require English polarity/rating targets and are not applied as AI labels"}
    write_json(RESULTS / "protocol.json", protocol)
    doc, line, checks = load_cached(args.data_dir.resolve(), include_lines=args.stage != "documents")
    write_json(RESULTS / "dataset_checks.json", checks)
    if args.stage in ("documents", "all"):
        run_documents(doc)
    if args.stage in ("lines", "all"):
        assert line is not None
        run_lines(line)
    print("Week12 transfer stage complete", flush=True)


if __name__ == "__main__":
    main()
