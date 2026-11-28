"""Y1 full-data perplexity experiment with validation-only thresholds.

No data loading or tokenization is performed here.  ``run_y1`` consumes the
aligned state prepared by common.py, fits only the 1,400 human training
articles, and uses the same article-trained LM for article and line scores.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (RESULTS, SCORES, document_variant_metrics, metrics,
                    write_csv, write_json, shared_scores)
from perplexity import BigramLanguageModel, predict, select_threshold


VARIANTS = ("human", "full", "front", "middle", "end")
EVALUATION_SPLITS = ("validation", "test")


def _score_frame(frame, token_lists, lm, unit):
    if len(frame) != len(token_lists):
        raise ValueError(f"{unit} tokens do not align with the source table")
    fields = ["source_id", "variant_type", "label", "split"]
    identity = frame[fields].reset_index(drop=True).copy()
    identity["line_idx"] = frame["line_idx"].to_numpy() if "line_idx" in frame else -1
    rows = []
    interval = 1000 if unit == "document" else 20000
    for index, tokens in enumerate(token_lists, 1):
        rows.append(lm.score(tokens))
        if index % interval == 0 or index == len(token_lists):
            print(f"Y1 {unit} scores {index}/{len(token_lists)}", flush=True)
    return pd.concat([identity, pd.DataFrame(rows)], axis=1)


def _evaluate(frame, mask):
    subset = frame.loc[mask]
    if subset.empty:
        return {"n": 0, "n_human": 0, "n_ai": 0, "macro_f1": None,
                "ai_f1": None, "auroc": None, "accuracy": None,
                "ai_precision": None, "ai_recall": None,
                "false_positive_rate": None, "tn": 0, "fp": 0, "fn": 0, "tp": 0}
    return metrics(subset["label"], subset["prediction"], subset["ai_score"])


def _document_types(document, split, threshold):
    """Type AI rates, plus human-versus-each-AI AUROC using raw AI scores."""
    subset = document.loc[document["split"] == split]
    rows = document_variant_metrics(subset, subset["prediction"], subset["ai_score"], split)
    return [{"experiment_id": "Y1_document", "threshold": threshold, **row} for row in rows]


def _line_types(line, split, threshold):
    rows = []
    in_split = (line["split"] == split) & line["eligible"]
    for variant in VARIANTS:
        mask = in_split & (line["variant_type"] == variant)
        group = line.loc[mask]
        rows.append({
            "experiment_id": "Y1_line", "split": split,
            "variant_type": variant, "threshold": threshold,
            **_evaluate(line, mask),
            "ai_prediction_rate": float(group["prediction"].mean()) if len(group) else None,
        })
    return rows


def _plot_ppl(document, line, selected):
    """Raw-PPL density histograms on log x axes; eligible test data only."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    for axis, (unit, frame) in zip(axes, (("document", document), ("line", line)), strict=True):
        mask = frame["split"] == "test"
        if unit == "line":
            mask &= frame["eligible"]
        subset = frame.loc[mask]
        values = subset["ppl"].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("PPL plots require positive finite test perplexities")
        low, high = float(values.min()), float(values.max())
        if low == high:
            low, high = low / 1.05, high * 1.05
        bins = np.geomspace(low / 1.01, high * 1.01, 35 if unit == "document" else 45)
        for label, name, color in ((0, "Human", "#3676B5"), (1, "AI", "#D87842")):
            group = subset.loc[subset["label"] == label, "ppl"]
            if len(group):
                axis.hist(group, bins=bins, density=True, alpha=.48,
                          label=f"{name} (n={len(group):,})", color=color,
                          edgecolor="white", linewidth=.35)
        log_boundary = -float(selected[unit]["threshold"])
        if log_boundary <= math.log(np.finfo(float).max):
            boundary = math.exp(log_boundary)
            # Keep the displayed domain tied to observed test scores.  A
            # validation threshold outside it remains recorded in the tables.
            if bins[0] <= boundary <= bins[-1]:
                axis.axvline(boundary, color="#333333", linewidth=1.1, linestyle="--",
                             label="Validation threshold")
        axis.set_xscale("log")
        axis.set(title=f"{unit.capitalize()} PPL | test only",
                 xlabel="Raw perplexity (log scale)", ylabel="Density per raw PPL")
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=.18)
    fig.suptitle("Y1 | Human-trained add-one bigram LM | full 10,000 articles", fontsize=13)
    fig.savefig(RESULTS / "y1_ppl_distributions.png", dpi=180)
    plt.close(fig)


def run_y1(state):
    """Fit on train-human articles, fix both thresholds on validation, test once.

    Required state entries: documents, lines (pandas tables), document_tokens,
    and line_tokens (aligned token lists).  ``eligible=False`` lines are still
    scored in the raw diagnostic CSV, but excluded from selection, evaluation,
    and the shared five-column line score file.  Original 0-based indices remain.
    """
    started = time.perf_counter()
    documents = state["documents"]
    lines = state["lines"]
    if len(documents) != 10000 or documents["split"].value_counts().to_dict() != {
        "train": 7000, "validation": 1500, "test": 1500
    }:
        raise ValueError("Y1 full run requires the original 10,000 articles (7000/1500/1500)")
    if len(state["document_tokens"]) != len(documents) or len(state["line_tokens"]) != len(lines):
        raise ValueError("Token cache is not aligned with full dataset tables")
    human_indices = np.flatnonzero((documents["split"] == "train") & (documents["label"] == 0))
    if len(human_indices) != 1400 or not (documents.iloc[human_indices]["variant_type"] == "human").all():
        raise ValueError("LM fit must contain exactly the 1,400 human training articles")
    train_ids = documents.iloc[human_indices]["source_id"].astype(str).tolist()
    if len(set(train_ids)) != 1400:
        raise ValueError("Human training source IDs must be unique")
    lm = BigramLanguageModel().fit([state["document_tokens"][int(i)] for i in human_indices])
    print(f"Y1 LM fitted: 1400 train-human articles, vocabulary={len(lm.vocabulary_):,}", flush=True)
    meta = lm.metadata()
    meta.update({
        "train_source_ids": train_ids,
        "sequence_unit": "one assembled human training article; BOS/EOS per article",
        "document_tokenization": "caller-supplied common Okt all-POS tokens; no stopword or punctuation removal",
        "line_scoring": "each line has its own BOS/EOS under the same article-trained LM",
        "line_idx_base": 0,
        "selection_split": "validation only; separate document and eligible-line thresholds",
        "test_policy": "fix both thresholds before calculating any test metrics; no score-direction reversal",
        "train_score_caveat": "human training articles were used to fit LM; their article/line PPL scores are in-sample, not out-of-fold",
        "excluded_line_policy": "unchanged AI lines retained in raw diagnostics only; excluded from line selection/evaluation/shared scores",
    })
    document = _score_frame(documents, state["document_tokens"], lm, "document")
    line = _score_frame(lines, state["line_tokens"], lm, "line")
    line["eligible"] = lines["eligible"].to_numpy(dtype=bool)
    line["line_number"] = (lines["line_number"].to_numpy() if "line_number" in lines
                           else line["line_idx"].to_numpy() + 1)
    train_id_set = set(train_ids)
    for frame in (document, line):
        frame["lm_train_article"] = frame["source_id"].astype(str).isin(train_id_set)
        frame["score_mode"] = np.where(frame["lm_train_article"], "lm_in_sample_human",
                                       np.where(frame["split"] == "train", "train_not_lm_fit", "heldout"))

    # Select both operating points before reading any test labels for metrics.
    selected = {}
    for unit, frame in (("document", document), ("line", line)):
        mask = frame["split"] == "validation"
        if unit == "line":
            mask &= frame["eligible"]
        selected[unit] = select_threshold(frame.loc[mask, "label"].tolist(),
                                          frame.loc[mask, "ai_score"].tolist())
    for unit, frame in (("document", document), ("line", line)):
        frame["prediction"] = predict(frame["ai_score"].tolist(), selected[unit]["threshold"])

    validation, test_results = [], []
    for split, output in (("validation", validation), ("test", test_results)):
        for unit, frame in (("document", document), ("line", line)):
            mask = frame["split"] == split
            if unit == "line":
                mask &= frame["eligible"]
            output.append({"experiment_id": f"Y1_{unit}", "unit": unit, "split": split,
                           "threshold": selected[unit]["threshold"], **_evaluate(frame, mask)})

    document_by_variant = {split: _document_types(document, split, selected["document"]["threshold"])
                           for split in EVALUATION_SPLITS}
    line_by_variant = {split: _line_types(line, split, selected["line"]["threshold"])
                       for split in EVALUATION_SPLITS}
    write_csv(SCORES / "y1_document_ppl.csv", document)
    write_csv(SCORES / "y1_line_ppl.csv", line)
    shared_scores(SCORES / "y1_document_scores.csv", document, "ai_score")
    shared_scores(SCORES / "y1_line_scores.csv", line.loc[line["eligible"]], "ai_score")
    write_csv(RESULTS / "y1_validation.csv", validation)
    write_csv(RESULTS / "y1_test.csv", test_results)
    for split in EVALUATION_SPLITS:
        write_csv(RESULTS / f"y1_document_{split}_by_variant.csv", document_by_variant[split])
        write_csv(RESULTS / f"y1_line_{split}_by_variant.csv", line_by_variant[split])
    meta["selections"] = selected
    meta["diagnostics"] = {
        "n_documents_scored": len(document), "n_lines_scored": len(line),
        "n_lines_eligible": int(line["eligible"].sum()),
        "n_lines_excluded": int((~line["eligible"]).sum()),
        "empty_documents": int(document["empty"].sum()),
        "empty_lines": int(line["empty"].sum()),
        "capped_ppl_documents": int(document["ppl_capped"].sum()),
        "capped_ppl_lines": int(line["ppl_capped"].sum()),
    }
    write_json(RESULTS / "y1_language_model.json", meta)
    _plot_ppl(document, line, selected)
    result = {
        "validation": validation, "test": test_results,
        "by_variant": line_by_variant["test"],
        "document_by_variant": document_by_variant,
        "line_by_variant": line_by_variant,
        "human_train_articles": len(human_indices), "lm": meta,
        "runtime_seconds": time.perf_counter() - started,
        "figure": str(RESULTS / "y1_ppl_distributions.png"),
    }
    write_json(RESULTS / "y1_summary.json", result)
    print(f"Y1 completed in {result['runtime_seconds']:.1f}s", flush=True)
    return result
