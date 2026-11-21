"""Verify saved full-data outputs without tokenizing, fitting, or predicting.

This audit recomputes metrics and validation-threshold choices from saved
scores.  It checks input preservation, model-fit ID provenance, score alignment,
OOF separation, and notebook execution.  Run after all experiment stages finish.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback
import zipfile

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from data_runtime import ORIGINAL_COLUMNS, validate_dataset_frames
from perplexity import select_threshold


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SCORES = RESULTS / "scores"
SCORE_FIELDS = ("source_id", "variant_type", "line_idx", "score", "split")
KEYS = ("source_id", "variant_type", "line_idx", "split")
VARIANTS = ("human", "full", "front", "middle", "end")
REPRESENTATIONS = ("fasttext_mean", "doc2vec_dbow", "tfidf_lsa")
SPLITS = ("train", "validation", "test")
K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31)
METRIC_FIELDS = ("n", "n_human", "n_ai", "macro_f1", "ai_f1", "auroc", "accuracy",
                 "ai_precision", "ai_recall", "false_positive_rate", "tn", "fp", "fn", "tp")


def _require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _finite_json(value, location="JSON"):
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_json(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json(item, f"{location}[{index}]")
    elif isinstance(value, (float, int)):
        _require(np.isfinite(value), f"Nonfinite number in {location}")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_null(value):
    return value is None or value == "" or (isinstance(value, (float, np.floating)) and np.isnan(value))


def _equal(actual, expected, message):
    if _is_null(expected):
        _require(_is_null(actual), f"{message}: expected null, got {actual!r}")
    elif isinstance(expected, (float, int, np.number)):
        _require(not _is_null(actual) and np.isfinite(float(actual)) and
                 np.isclose(float(actual), float(expected), rtol=1e-10, atol=1e-12),
                 f"{message}: expected {expected!r}, got {actual!r}")
    else:
        _require(actual == expected, f"{message}: expected {expected!r}, got {actual!r}")


def _binary_metrics(labels, predictions, scores):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    scores = np.asarray(scores, dtype=float)
    _require(len(labels) > 0 and len(labels) == len(predictions) == len(scores), "Invalid metric input lengths")
    _require(np.isin(labels, [0, 1]).all() and np.isin(predictions, [0, 1]).all(), "Nonbinary labels/predictions")
    _require(np.isfinite(scores).all(), "Nonfinite metric scores")
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return {"n": len(labels), "n_human": int((labels == 0).sum()), "n_ai": int((labels == 1).sum()),
            "macro_f1": f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0),
            "ai_f1": f1_score(labels, predictions, zero_division=0),
            "auroc": roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else None,
            "accuracy": accuracy_score(labels, predictions),
            "ai_precision": precision_score(labels, predictions, zero_division=0),
            "ai_recall": recall_score(labels, predictions, zero_division=0),
            "false_positive_rate": fp / (tn + fp) if tn + fp else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def _bool_column(series):
    mapping = {True: True, False: False, "True": True, "False": False, "true": True, "false": False}
    result = series.map(mapping)
    _require(result.notna().all(), f"Invalid boolean values in {series.name}")
    return result.astype(bool)


class OutputAudit:
    def __init__(self, require_notebook=True, require_oof=True):
        self.require_notebook = require_notebook
        self.require_oof = require_oof
        self.checked_files = set()
        self.checks = []
        self.metric_rows = 0
        self.documents = None
        self.lines = None
        self.shared = {}
        self.notebook_details = None

    def json(self, path):
        path = Path(path)
        value = json.loads(path.read_text(encoding="utf-8"),
                           parse_constant=lambda word: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {word}")))
        _finite_json(value, path.name)
        self.checked_files.add(path)
        return value

    def csv(self, path):
        path = Path(path)
        table = pd.read_csv(path, dtype={"source_id": str}, keep_default_na=False,
                            encoding="utf-8-sig", float_precision="round_trip")
        self.checked_files.add(path)
        if "line_idx" in table:
            values = pd.to_numeric(table["line_idx"], errors="raise")
            _require(np.isfinite(values).all() and np.equal(values, np.floor(values)).all(), f"Invalid line_idx: {path}")
            table["line_idx"] = values.astype(int)
        return table

    def check(self, name, function):
        result = function()
        self.checks.append({"name": name, "passed": True, "details": result})
        return result

    def aligned(self, actual, expected, description):
        _require(set(KEYS) <= set(actual), f"Missing identity columns: {description}")
        _require(not actual.duplicated(list(KEYS)).any(), f"Duplicate identities: {description}")
        left = actual.set_index(list(KEYS)).sort_index()
        right = expected.set_index(list(KEYS)).sort_index()
        _require(left.index.equals(right.index), f"Identities/count/splits differ: {description}")
        if "label" in actual and "label" in expected:
            _require(np.array_equal(pd.to_numeric(left["label"]).to_numpy(dtype=int), right["label"].to_numpy(dtype=int)),
                     f"Labels differ from original data: {description}")
        return left, right

    def shared_score(self, path, expected):
        table = self.csv(path)
        _require(tuple(table.columns) == SCORE_FIELDS, f"Shared scores must have exactly five ordered columns: {path}")
        self.aligned(table, expected, str(path))
        scores = pd.to_numeric(table["score"], errors="raise").to_numpy(dtype=float)
        _require(np.isfinite(scores).all(), f"Nonfinite shared score: {path}")
        table["score"] = scores
        if Path(path).parent == SCORES:
            self.shared[Path(path).name] = table
        return table

    def same_scores(self, actual, expected, actual_column="score", expected_column="score", name="scores"):
        left, right = self.aligned(actual, expected, name)
        _require(np.allclose(left[actual_column].to_numpy(dtype=float), right[expected_column].to_numpy(dtype=float),
                             rtol=1e-12, atol=1e-12), f"Score values differ: {name}")

    def metric_row(self, saved, calculated, name):
        for field in METRIC_FIELDS:
            _require(field in saved, f"Missing metric {field}: {name}")
            _equal(saved[field], calculated[field], f"{name}.{field}")
        self.metric_rows += 1

    def data_integrity(self):
        frames = {}
        for split in ("all", *SPLITS):
            path = DATA / f"plcm_v8_{split}.csv"
            frames[split] = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            self.checked_files.add(path)
        calculated = validate_dataset_frames(frames)
        saved = self.json(DATA / "dataset_report.json")
        _require(saved["integrity"] == calculated["integrity"], "Saved input-integrity report differs")
        _require(saved["splits"] == calculated["splits"], "Saved input counts differ")
        _require(saved["distributions"] == calculated["distributions"], "Saved distributions differ")
        _require(saved["schema"]["columns"] == list(ORIGINAL_COLUMNS), "Original input schema differs")
        _require(saved["line_idx_base"] == saved["unchanged_input_index_base"] == 0, "Input line indices must be 0-based")
        _require(saved["quality_filter_applied"] is False, "Unexpected automatic quality filtering")
        _require(calculated["splits"]["all"]["n_lines_total"] == 153487, "Expected 153487 original lines")
        _require(calculated["splits"]["all"]["n_lines_excluded"] == 1862, "Expected 1862 unchanged AI lines")
        _require(calculated["splits"]["all"]["n_lines_eligible"] == 151625, "Expected 151625 eligible lines")
        _require(calculated["distributions"]["quality_status"] == {"pass": 4982, "review_needed": 3018, "human": 2000},
                 "Original quality-status counts changed")
        for split, item in saved["input"]["csvs"].items():
            _require(_hash(DATA / f"plcm_v8_{split}.csv") == item["sha256"], f"Input hash changed: {split}")
        archive_info = saved["input"].get("archive")
        archive_checked = False
        if archive_info and Path(archive_info["path"]).is_file():
            archive_path = Path(archive_info["path"])
            _require(_hash(archive_path) == archive_info["sha256"], "Source archive hash changed")
            with zipfile.ZipFile(archive_path) as archive:
                for split, item in saved["input"]["csvs"].items():
                    raw = archive.read(item["archive_member"])
                    _require(hashlib.sha256(raw).hexdigest() == _hash(DATA / f"plcm_v8_{split}.csv"),
                             f"Original archive bytes differ: {split}")
            archive_checked = True
        documents = frames["all"].copy()
        documents["label"] = (documents["variant_type"] != "human").astype(int)
        documents["split"] = documents["source_split"]
        documents["line_idx"] = -1
        rows = []
        for record in documents.to_dict("records"):
            ignored = set(json.loads(record["unchanged_ai_line_indices"]))
            labels = json.loads(record["line_labels"])
            for index, label in enumerate(labels):
                rows.append({"source_id": record["source_id"], "variant_type": record["variant_type"],
                             "line_idx": index, "split": record["source_split"], "label": label,
                             "eligible": index not in ignored, "line_number": index + 1})
        self.documents = documents
        self.lines = pd.DataFrame(rows)
        self.train_ids = set(documents.loc[documents["split"] == "train", "source_id"])
        self.human_train_ids = set(documents.loc[(documents["split"] == "train") &
                                                (documents["variant_type"] == "human"), "source_id"])
        manifest = self.csv(DATA / "line_manifest.csv")
        left, right = self.aligned(manifest, self.lines, "line manifest")
        _require(np.array_equal(_bool_column(left["eligible"]), right["eligible"]), "Manifest eligible flags differ")
        _require(np.array_equal(left["line_number"].to_numpy(dtype=int), right["line_number"]), "Manifest one-based display numbers differ")
        config = self.json(RESULTS / "run_config.json")
        _require(config["seed"] == 20261119 and config["n_documents"] == 10000, "Incorrect run seed/count")
        _require(config["document_split_counts"] == {"train": 7000, "validation": 1500, "test": 1500}, "Incorrect document splits")
        for field, expected in (("n_lines_total", 153487), ("n_lines_eligible", 151625), ("n_lines_excluded", 1862)):
            _require(config[field] == expected, f"Run-config mismatch: {field}")
        tokenization = config["tokenization"]
        _require(tokenization["norm"] is False and tokenization["stem"] is False and tokenization["all_pos"] is True,
                 "Okt settings changed")
        _require(tokenization["remove_punctuation"] is False and tokenization["stopwords"] == [], "Unexpected token removal")
        _require(config["line_idx_base"] == config["unchanged_input_index_base"] == 0, "Incorrect runtime index base")
        _require(config["quality_filter_applied"] is False and config["original_csvs_modified"] is False, "Input policy changed")
        self.run_config = config
        return {"documents": 10000, "splits": {split: len(frames[split]) for split in SPLITS},
                "original_columns": 23, "original_cell_values_match": True, "archive_bytes_checked": archive_checked,
                "lines": 153487, "eligible_lines": 151625, "excluded_lines": 1862,
                "line_idx_base": 0, "quality_status": calculated["distributions"]["quality_status"]}

    def y1_outputs(self):
        document = self.csv(SCORES / "y1_document_ppl.csv")
        line = self.csv(SCORES / "y1_line_ppl.csv")
        for unit, frame, expected in (("document", document, self.documents), ("line", line, self.lines)):
            left, right = self.aligned(frame, expected, f"Y1 raw {unit}")
            for field in ("nll", "ppl", "ai_score", "oov_rate", "n_tokens", "n_predictions"):
                _require(np.isfinite(pd.to_numeric(frame[field]).to_numpy(dtype=float)).all(), f"Nonfinite Y1 {unit}/{field}")
            _require(np.allclose(frame["ai_score"], -frame["nll"], rtol=1e-12, atol=1e-12), f"Y1 {unit} score direction differs")
            _require((frame["ppl"] > 0).all() and (frame["nll"] >= 0).all(), f"Invalid Y1 {unit} PPL/NLL")
            capped = _bool_column(frame["ppl_capped"])
            _require(np.allclose(np.log(frame.loc[~capped, "ppl"]), frame.loc[~capped, "nll"], rtol=1e-12, atol=1e-12),
                     f"PPL is not exp(NLL): {unit}")
            _require(frame["oov_rate"].between(0, 1).all(), f"Invalid Y1 {unit} OOV rates")
            _require((frame["n_tokens"] > 0).all() and not _bool_column(frame["empty"]).any(), f"Empty Y1 {unit}")
            _require(np.array_equal(frame["n_predictions"], frame["n_tokens"] + 1), f"Incorrect EOS averaging: {unit}")
            _require(np.array_equal(_bool_column(frame["lm_train_article"]), frame["source_id"].isin(self.human_train_ids)),
                     f"Incorrect LM-fit provenance flags: {unit}")
            if unit == "line":
                _require(np.array_equal(_bool_column(left["eligible"]), right["eligible"]), "Raw Y1 eligibility flags differ")
        line["eligible"] = _bool_column(line["eligible"])
        document_score = self.shared_score(SCORES / "y1_document_scores.csv", self.documents)
        line_score = self.shared_score(SCORES / "y1_line_scores.csv", self.lines.loc[self.lines["eligible"]])
        self.same_scores(document_score, document, expected_column="ai_score", name="Y1 shared document scores")
        self.same_scores(line_score, line.loc[line["eligible"]], expected_column="ai_score", name="Y1 shared eligible-line scores")
        meta = self.json(RESULTS / "y1_language_model.json")
        fit_ids = meta["train_source_ids"]
        _require(len(fit_ids) == 1400 and set(fit_ids) == self.human_train_ids, "LM was not fitted to exactly 1400 train-human IDs")
        _require(meta["training_documents"] == 1400 and meta["alpha"] == 1.0 and
                 meta["model"] == "additive_one_bigram", "Incorrect Y1 language-model configuration")
        for unit, frame in (("document", document), ("line", line)):
            mask = frame["split"] == "validation"
            if unit == "line":
                mask &= frame["eligible"]
            selected = select_threshold(frame.loc[mask, "label"].tolist(), frame.loc[mask, "ai_score"].tolist())
            recorded = meta["selections"][unit]
            _equal(recorded["threshold"], selected["threshold"], f"Y1 {unit} validation-only threshold")
            _require(recorded["n_candidates"] == selected["n_candidates"], f"Threshold candidates changed: {unit}")
            _require(np.array_equal(frame["prediction"].to_numpy(dtype=int),
                                    (frame["ai_score"].to_numpy(dtype=float) >= recorded["threshold"]).astype(int)),
                     f"Y1 predictions do not use the frozen threshold: {unit}")
        for split in ("validation", "test"):
            table = self.csv(RESULTS / f"y1_{split}.csv")
            _require(len(table) == 2 and set(table["unit"]) == {"document", "line"}, f"Incorrect Y1 {split} table")
            for unit, frame in (("document", document), ("line", line)):
                mask = frame["split"] == split
                if unit == "line":
                    mask &= frame["eligible"]
                row = table.loc[table["unit"] == unit].iloc[0]
                _equal(row["threshold"], meta["selections"][unit]["threshold"], f"Frozen {split}/{unit} threshold")
                self.metric_row(row, _binary_metrics(frame.loc[mask, "label"], frame.loc[mask, "prediction"],
                                                    frame.loc[mask, "ai_score"]), f"Y1 {split}/{unit}")
            doc_types = self.csv(RESULTS / f"y1_document_{split}_by_variant.csv")
            subset = document.loc[document["split"] == split]
            self.variant_rows(doc_types, subset, "ai_score", f"Y1 document {split}")
            line_types = self.csv(RESULTS / f"y1_line_{split}_by_variant.csv")
            _require(len(line_types) == 5 and set(line_types["variant_type"]) == set(VARIANTS), f"Missing line types: {split}")
            for variant in VARIANTS:
                group = line.loc[(line["split"] == split) & line["eligible"] & (line["variant_type"] == variant)]
                row = line_types.loc[line_types["variant_type"] == variant].iloc[0]
                self.metric_row(row, _binary_metrics(group["label"], group["prediction"], group["ai_score"]),
                                f"Y1 line {split}/{variant}")
                _equal(row["ai_prediction_rate"], group["prediction"].mean(), f"Y1 line AI rate {split}/{variant}")
        summary = self.json(RESULTS / "y1_summary.json")
        _require(summary["human_train_articles"] == 1400, "Y1 summary fit count differs")
        _require(summary["lm"]["train_source_ids"] == fit_ids, "Y1 summary fit IDs differ")
        self.y1_document = document
        self.y1_line = line
        return {"lm_human_train_articles": 1400, "document_scores": len(document_score),
                "eligible_line_scores": len(line_score), "validation_thresholds_recomputed": 2,
                "score_direction": "-mean_nll, fixed", "unchanged_lines_in_shared_scores": 0}

    def variant_rows(self, table, frame, score_column, name):
        _require(len(table) == 5 and set(table["variant_type"]) == set(VARIANTS), f"Missing/duplicated diagnostic types: {name}")
        variants = frame["variant_type"].to_numpy()
        labels = (variants != "human").astype(int)
        predictions = frame["prediction"].to_numpy(dtype=int)
        scores = frame[score_column].to_numpy(dtype=float)
        for variant in VARIANTS:
            row = table.loc[table["variant_type"] == variant].iloc[0]
            mask = variants == variant
            _equal(row["n"], int(mask.sum()), f"{name}/{variant}/n")
            _equal(row["ai_prediction_rate"], predictions[mask].mean(), f"{name}/{variant}/AI rate")
            _equal(row["human_false_positive_rate"], predictions[mask].mean() if variant == "human" else None,
                   f"{name}/{variant}/human FPR")
            paired = (variants == "human") | mask
            expected_auc = roc_auc_score(labels[paired], scores[paired]) if variant != "human" else None
            _equal(row["human_vs_variant_auroc"], expected_auc, f"{name}/{variant}/paired AUROC")
            self.metric_rows += 1

    def y2_outputs(self):
        settings = self.json(RESULTS / "y2_settings.json")
        _require(len(settings["train_source_ids"]) == 7000 and set(settings["train_source_ids"]) == self.train_ids,
                 "Y2 fit IDs must be exactly the 7000 original training IDs")
        _require(settings["frozen_before_test"] is True and tuple(settings["k_candidates"]) == K_VALUES,
                 "Y2 selection policy differs")
        comparison = self.csv(RESULTS / "y2_comparison.csv")
        grid = self.csv(RESULTS / "y2_validation_grid.csv")
        tests = self.csv(RESULTS / "y2_test.csv")
        _require(len(comparison) == len(tests) == 3 and len(grid) == 27, "Incomplete Y2 representation/grid tables")
        for table in (comparison, grid, tests):
            _require(set(table["representation"]) == set(REPRESENTATIONS), "Unexpected Y2 representations")
        by_variant = self.csv(RESULTS / "y2_document_by_variant.csv")
        _require(len(by_variant) == 30, "Expected 30 Y2 validation/test type diagnostics")
        self.y2_details = {}
        for name in REPRESENTATIONS:
            config = settings["representations"][name]
            _require(config["n_train"] == 7000 and config["n_documents"] == 10000, f"Wrong representation fit size: {name}")
            _require(config["fit_scope"] == "train_tokens only", f"Incorrect fit scope: {name}")
            if name == "tfidf_lsa":
                _require(config["actual_components"] == config["requested_components"] == 100, "LSA must have actual 100 dimensions")
            else:
                _require(config["vector_size"] == 100 and config["workers"] == 1, f"Incorrect deterministic representation config: {name}")
            vector_path = RESULTS / f"vectors_{name}.npz"
            checkpoint_path = RESULTS / f"vectors_{name}.checkpoint.json"
            checkpoint = self.json(checkpoint_path)
            _require(checkpoint["sha256"] == _hash(vector_path), f"Vector checkpoint hash differs: {name}")
            self.checked_files.add(vector_path)
            with np.load(vector_path, allow_pickle=False) as arrays:
                vectors = arrays["vectors"]
                _require(vectors.shape == (10000, 100) and np.isfinite(vectors).all(), f"Invalid vector matrix: {name}")
                _require(np.array_equal(arrays["source_ids"], self.documents["source_id"].to_numpy(dtype=str)), f"Vector IDs not aligned: {name}")
                _require(np.array_equal(arrays["split"], self.documents["split"].to_numpy(dtype=str)), f"Vector splits not aligned: {name}")
                lengths = np.linalg.norm(vectors, axis=1)
                _require(np.all(np.isclose(lengths, 1, atol=2e-5) | (lengths == 0)), f"Vectors are not normalized: {name}")
                _require(int((lengths == 0).sum()) == config["zero_vector_count"], f"Zero-vector count differs: {name}")
            candidates = grid.loc[grid["representation"] == name]
            _require(len(candidates) == 9 and set(candidates["k"]) == set(K_VALUES), f"Incorrect k grid: {name}")
            best = max(candidates.to_dict("records"), key=lambda row: (row["macro_f1"], row["auroc"], -row["k"]))
            k = int(best["k"])
            _require(settings["selected_k"][name] == k, f"k not selected from validation: {name}")
            saved_comparison = comparison.loc[comparison["representation"] == name].iloc[0]
            _require(saved_comparison["k"] == k and saved_comparison["dimension"] == 100, f"Incorrect comparison setting: {name}")
            for field in ("macro_f1", "auroc"):
                _equal(saved_comparison[f"val_{field}"], best[field], f"Y2 {name} best validation {field}")
            frame = self.csv(SCORES / f"y2_{name}_details.csv")
            self.aligned(frame, self.documents, f"Y2 details {name}")
            probability = frame["ai_probability"].to_numpy(dtype=float)
            _require(np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)), f"Invalid KNN probabilities: {name}")
            _require(np.allclose(probability * k, np.round(probability * k), atol=1e-9), f"Scores do not match uniform k-neighbor votes: {name}")
            _require(np.array_equal(frame["prediction"].to_numpy(dtype=int), (probability > .5).astype(int)), f"Incorrect KNN predictions: {name}")
            _require((frame.loc[frame["split"] == "train", "score_mode"] == "leave_self_out_neighbors_not_oof").all(),
                     f"Main train scores incorrectly labelled OOF: {name}")
            shared = self.shared_score(SCORES / f"y2_{name}_scores.csv", self.documents)
            self.same_scores(shared, frame, expected_column="ai_probability", name=f"Y2 shared/detail {name}")
            for split in ("validation", "test"):
                subset = frame.loc[frame["split"] == split]
                actual = _binary_metrics(subset["label"], subset["prediction"], subset["ai_probability"])
                recorded = best if split == "validation" else tests.loc[tests["representation"] == name].iloc[0]
                self.metric_row(recorded, actual, f"Y2 {name}/{split}")
                diagnostics = by_variant.loc[(by_variant["representation"] == name) & (by_variant["split"] == split)]
                self.variant_rows(diagnostics, subset, "ai_probability", f"Y2 {name}/{split}")
            self.y2_details[name] = frame
        winner = max(comparison.to_dict("records"), key=lambda row: (row["val_macro_f1"], row["val_auroc"],
                                                                    -REPRESENTATIONS.index(row["representation"])))["representation"]
        _require(settings["best_representation"] == winner, "Winning representation not selected on validation")
        best_shared = self.shared_score(SCORES / "y2_best_knn_scores.csv", self.documents)
        self.same_scores(best_shared, self.shared[f"y2_{winner}_scores.csv"], name="Winning KNN score copy")
        test_variants = self.csv(RESULTS / "y2_document_test_by_variant.csv")
        pd.testing.assert_frame_equal(test_variants.reset_index(drop=True),
                                      by_variant.loc[by_variant["split"] == "test"].reset_index(drop=True))
        summary = self.json(RESULTS / "y2_summary.json")
        _require(summary["best_representation"] == winner and summary["selected_k"] == settings["selected_k"], "Y2 summary selection differs")
        _require(summary["train_scores_are_oof"] is False, "Ordinary train KNN scores must not claim OOF")
        self.y2_settings = settings
        self.winner = winner
        return {"train_articles_per_representation": 7000, "representations": list(REPRESENTATIONS),
                "dimensions": 100, "k_grid_rows": 27, "selected_k": settings["selected_k"],
                "winner": winner, "test_used_for_selection": False}

    def y3_outputs(self):
        summary = self.json(RESULTS / "y3_summary.json")
        points = self.csv(RESULTS / "y3_tsne_points.csv")
        _require(len(points) == 750 and points["source_id"].nunique() == 750, "t-SNE must contain 750 unique articles")
        _require(points["variant_type"].value_counts().to_dict() == {variant: 150 for variant in VARIANTS}, "t-SNE not balanced 150/type")
        _require(set(points["split"]) == {"test"}, "t-SNE must use test articles only")
        original = self.documents.set_index("source_id")
        _require(set(points["source_id"]) <= set(original.index), "Unknown t-SNE source IDs")
        _require(np.array_equal(original.loc[points["source_id"], "variant_type"].to_numpy(), points["variant_type"].to_numpy()), "t-SNE types differ from original")
        _require(np.isfinite(points[["x", "y"]].to_numpy(dtype=float)).all(), "Nonfinite t-SNE coordinates")
        _require(summary["representation"] == self.winner, "t-SNE did not use the validation-selected representation")
        for field, expected in (("n", 750), ("per_variant", 150), ("perplexity", 30), ("seed", 20261119),
                                ("trustworthiness_neighbors", 10), ("metric", "cosine"), ("init", "pca")):
            _equal(summary[field], expected, f"t-SNE {field}")
        _require(np.isfinite(summary["trustworthiness"]) and 0 <= summary["trustworthiness"] <= 1,
                 "Invalid t-SNE trustworthiness")
        return {"test_articles": 750, "per_variant": 150, "perplexity": 30,
                "trustworthiness": summary["trustworthiness"], "representation": self.winner}

    def oof_outputs(self):
        summary = self.json(RESULTS / "oof_summary.json")
        manifest = self.csv(RESULTS / "oof_fold_manifest.csv")
        train_docs = self.documents.loc[self.documents["split"] == "train"]
        train_lines = self.lines.loc[(self.lines["split"] == "train") & self.lines["eligible"]]
        self.aligned(manifest, train_docs, "OOF fold manifest")
        _require("fold" in manifest and set(manifest["fold"]) == set(range(1, 6)), "OOF must use folds 1..5")
        _require(not manifest["source_id"].duplicated().any(), "An article appears in more than one OOF holdout fold")
        merged_parts = {"y1_document": [], "y1_line": [], "y2_best_knn": []}
        all_hold_ids = []
        for fold in range(1, 6):
            folder = RESULTS / "oof_folds" / f"fold_{fold}"
            meta = self.json(folder / "metadata.json")
            _require(meta["fold"] == fold, "OOF metadata fold number differs")
            hold_ids = set(meta["hold_source_ids"])
            fit_ids = set(meta["fit_source_ids"])
            lm_ids = set(meta["lm_human_source_ids"])
            manifest_ids = set(manifest.loc[manifest["fold"] == fold, "source_id"])
            _require(len(meta["hold_source_ids"]) == len(hold_ids) == 1400, f"Fold {fold} holdout IDs must be unique1400")
            _require(len(meta["fit_source_ids"]) == len(fit_ids) == 5600, f"Fold {fold} fit IDs must be unique5600")
            _require(len(meta["lm_human_source_ids"]) == len(lm_ids) == 1120, f"Fold {fold} human LM fit IDs must be unique1120")
            _require(hold_ids == manifest_ids and fit_ids == self.train_ids - hold_ids and not fit_ids & hold_ids,
                     f"Fold {fold} fit/holdout provenance or disjointness failed")
            _require(lm_ids == fit_ids & self.human_train_ids, f"Fold {fold} LM used nonhuman/holdout data")
            for field, expected in (("n_fit_articles", 5600), ("n_holdout_articles", 1400), ("n_lm_human_articles", 1120)):
                _require(meta[field] == expected, f"Fold {fold} count mismatch: {field}")
            _require(meta["selected_representation"] == self.winner and
                     meta["selected_k"] == self.y2_settings["selected_k"][self.winner], f"Fold {fold} changed the frozen model selection")
            _require(meta["representation_settings"]["n_train"] == 5600, f"Fold {fold} representation fit scope differs")
            hold_docs = train_docs.loc[train_docs["source_id"].isin(hold_ids)]
            hold_lines = train_lines.loc[train_lines["source_id"].isin(hold_ids)]
            _require(hold_docs["variant_type"].value_counts().to_dict() == {variant: 280 for variant in VARIANTS},
                     f"Fold {fold} is not stratified by variant")
            for kind, expected in (("y1_document", hold_docs), ("y1_line", hold_lines), ("y2_best_knn", hold_docs)):
                table = self.shared_score(folder / f"{kind}_scores.csv", expected)
                if kind == "y2_best_knn":
                    _require(table["score"].between(0, 1).all(), f"Fold {fold} KNN score outside0..1")
                merged_parts[kind].append(table)
            checkpoint = self.json(folder / "checkpoint.json")
            hashes = checkpoint.get("artifacts", checkpoint.get("hashes", checkpoint.get("files")))
            _require(isinstance(hashes, dict) and len(hashes) >= 4, f"Fold {fold} checkpoint must hash its four outputs")
            for relative, digest in hashes.items():
                path = folder / relative
                if not path.is_file():
                    path = RESULTS / relative
                _require(path.is_file(), f"Missing fold checkpoint artifact: {relative}")
                actual_digest = digest["sha256"] if isinstance(digest, dict) else digest
                _require(_hash(path) == actual_digest, f"Fold {fold} checkpoint hash mismatch: {relative}")
                self.checked_files.add(path)
            all_hold_ids.extend(meta["hold_source_ids"])
        _require(len(all_hold_ids) == 7000 and len(set(all_hold_ids)) == 7000 and set(all_hold_ids) == self.train_ids,
                 "OOF holdout predictions must cover every train article exactly once")
        original_scores = {"y1_document": self.shared["y1_document_scores.csv"],
                           "y1_line": self.shared["y1_line_scores.csv"],
                           "y2_best_knn": self.shared["y2_best_knn_scores.csv"]}
        for kind, expected_train in (("y1_document", train_docs), ("y1_line", train_lines), ("y2_best_knn", train_docs)):
            merged = self.shared_score(SCORES / f"{kind}_oof_train_scores.csv", expected_train)
            folded = pd.concat(merged_parts[kind], ignore_index=True)
            self.same_scores(merged, folded, name=f"Merged OOF fold predictions: {kind}")
            expected_all = self.lines.loc[self.lines["eligible"]] if kind == "y1_line" else self.documents
            fusion = self.shared_score(SCORES / f"{kind}_oof_fusion_scores.csv", expected_all)
            self.same_scores(fusion.loc[fusion["split"] == "train"], merged, name=f"OOF train section of fusion: {kind}")
            outer = original_scores[kind]
            self.same_scores(fusion.loc[fusion["split"] != "train"], outer.loc[outer["split"] != "train"],
                             name=f"Unchanged heldout section of fusion: {kind}")
        _require(summary["n_train_articles"] == 7000 and summary["n_folds"] == 5, "Incorrect OOF summary counts")
        _require(summary["selected_representation"] == self.winner, "OOF summary changed model selection")
        return {"folds": 5, "articles_scored_once": 7000, "fit_articles_per_fold": 5600,
                "holdout_articles_per_fold": 1400, "human_lm_articles_per_fold": 1120,
                "fit_holdout_intersection": 0, "validation_test_used_for_fold_fitting": False,
                "fusion_heldout_scores_unchanged": True}

    def execution_artifacts(self):
        summary = self.json(RESULTS / "summary.json")
        if "run_config" in summary:
            _require(summary["run_config"]["n_documents"] == 10000, "Final summary has an outdated document count")
        if "y2" in summary:
            _require(summary["y2"]["best_representation"] == self.winner, "Final summary has an outdated representation")
        for stage in ("Y1", "Y2", "Y3", *(("OOF",) if self.require_oof else ())):
            checkpoint = self.json(RESULTS / "checkpoints" / f"{stage}.json")
            _require(isinstance(checkpoint.get("artifacts"), dict) and checkpoint["artifacts"], f"Missing stage artifact hashes: {stage}")
            for relative, digest in checkpoint["artifacts"].items():
                path = RESULTS / relative
                _require(path.is_file() and _hash(path) == digest, f"Stage checkpoint hash mismatch: {stage}/{relative}")
                self.checked_files.add(path)
        notebook_details = {"required": self.require_notebook}
        if self.require_notebook:
            paths = sorted(ROOT.glob("*.ipynb"))
            _require(len(paths) == 1, "Expected exactly one deliverable notebook in the full project root")
            path = paths[0]
            notebook = nbformat.read(path, as_version=4)
            self.checked_files.add(path)
            cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            _require(len(cells) >= 6, "Notebook does not include all required experiment stages")
            _require(all(cell.execution_count is not None for cell in cells), "Notebook contains unexecuted code cells")
            _require(all(output.output_type != "error" for cell in cells for output in cell.get("outputs", [])), "Notebook contains an execution error")
            source = "\n".join(cell.source for cell in cells)
            for stage in ("y1", "y2", "y3", *(("oof",) if self.require_oof else ())):
                _require(f"stage_{stage}" in source or f"run_{stage}" in source,
                         f"Notebook is missing the {stage} stage")
            notebook_details.update({"path": path.name, "executed_code_cells": len(cells), "error_outputs": 0})
            self.notebook_details = {"path": path.name, "sha256": _hash(path),
                                     "executed_code_cells": len(cells), "error_outputs": 0}
        return {"stage_checkpoint_hashes_match": True, "summary_json_finite": True, "notebook": notebook_details}

    def run(self):
        steps = [("Original input, split and 0-based line integrity", self.data_integrity),
                 ("Y1 fit scope, scores, validation thresholds and metrics", self.y1_outputs),
                 ("Y2 fit scope, saved vectors, selection and metrics", self.y2_outputs),
                 ("Y3 balanced test visualization metadata", self.y3_outputs)]
        if self.require_oof:
            steps.append(("OOF source separation, score coverage and fusion integrity", self.oof_outputs))
        steps.append(("Final summary, stage hashes and executed notebook", self.execution_artifacts))
        passed = True
        for name, function in steps:
            try:
                self.check(name, function)
            except Exception as error:
                passed = False
                self.checks.append({"name": name, "passed": False, "error": str(error),
                                    "traceback": traceback.format_exc()})
                break
        hashes = {path.relative_to(ROOT).as_posix(): _hash(path) for path in sorted(self.checked_files) if path.is_file() and path.is_relative_to(ROOT)}
        report = {"passed": passed, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "scope": "saved full-dataset outputs only; no tokenization, fitting or new model predictions",
                  "require_notebook": self.require_notebook, "require_oof": self.require_oof,
                  "checks": self.checks, "metric_rows_recomputed": self.metric_rows,
                  "files_hashed": len(hashes), "file_sha256": hashes,
                  "notebook": self.notebook_details}
        path = RESULTS / "verification_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = path.with_suffix(".json.tmp")
        stage.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        stage.replace(path)
        return report


def verify_outputs(require_notebook=True, require_oof=True):
    return OutputAudit(require_notebook=require_notebook, require_oof=require_oof).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-notebook", action="store_true", help="Partial audit before notebook execution")
    parser.add_argument("--skip-oof", action="store_true", help="Partial audit before OOF completion")
    arguments = parser.parse_args()
    report = verify_outputs(require_notebook=not arguments.skip_notebook, require_oof=not arguments.skip_oof)
    print(json.dumps({"passed": report["passed"], "checks": len(report["checks"]),
                      "metric_rows_recomputed": report["metric_rows_recomputed"],
                      "files_hashed": report["files_hashed"],
                      "report": str(RESULTS / "verification_report.json")}, ensure_ascii=False), flush=True)
    if not report["passed"]:
        print(report["checks"][-1]["error"], flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
