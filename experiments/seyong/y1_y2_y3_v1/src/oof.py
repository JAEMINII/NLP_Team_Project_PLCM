"""Supplemental train OOF scores for future fusion; no model selection or fusion.

Five variant-stratified folds refit the human-only Y1 LM and the already selected
Y2 representation/KNN inside each fold.  Completed folds have independent,
content-verified checkpoints.  The fusion-ready files replace original train
scores with these OOF scores and preserve the main run's validation/test scores.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import (ROOT, RESULTS, SCORES, SEED, SCORE_FIELDS, VARIANTS,
                    file_hash, shared_scores, write_csv, write_json)
from perplexity import BigramLanguageModel
from y2 import build_representation, knn_scores


N_FOLDS = 5
CHECKPOINT_VERSION = "full_y_oof_v1"
KEY_FIELDS = ("source_id", "variant_type", "line_idx", "split")
FOLD_FILENAMES = {
    "y1_document": "y1_document_scores.csv",
    "y1_line": "y1_line_scores.csv",
    "y2_best_knn": "y2_best_knn_scores.csv",
}
BASE_FILENAMES = {
    "y1_document": "y1_document_scores.csv",
    "y1_line": "y1_line_scores.csv",
    "y2_best_knn": "y2_best_knn_scores.csv",
}


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def _identity(frame):
    result = frame.loc[:, list(KEY_FIELDS)].copy().reset_index(drop=True)
    result["source_id"] = result["source_id"].astype(str)
    result["variant_type"] = result["variant_type"].astype(str)
    result["split"] = result["split"].astype(str)
    result["line_idx"] = result["line_idx"].astype(int)
    return result


def _keys(frame):
    return list(_identity(frame).itertuples(index=False, name=None))


def _score_frame(frame, scores):
    result = _identity(frame)
    result["score"] = np.asarray(scores, dtype=float)
    return result.loc[:, list(SCORE_FIELDS)]


def _validate_scores(table, expected, name):
    if list(table.columns) != list(SCORE_FIELDS):
        raise ValueError(f"{name}: shared score columns must be exactly {list(SCORE_FIELDS)}")
    if len(table) != len(expected) or _keys(table) != _keys(expected):
        raise ValueError(f"{name}: score identities/order differ from expected original rows")
    if table.duplicated(list(KEY_FIELDS)).any():
        raise ValueError(f"{name}: duplicate article/line score identity")
    values = table["score"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: nonfinite score")
    if name.startswith("y2") and (np.any(values < 0) or np.any(values > 1)):
        raise ValueError(f"{name}: KNN scores must be AI-neighbor proportions in [0, 1]")


def _read_scores(path):
    # round_trip preserves the exact stored float when original held-out scores
    # are read and written into a fusion-ready file.
    return pd.read_csv(path, dtype={"source_id": str, "variant_type": str, "split": str},
                       keep_default_na=False, float_precision="round_trip")


def _token_fingerprint(documents, lines, document_tokens, line_tokens, train_positions,
                       eligible_train_line_positions):
    digest = hashlib.sha256()
    for unit, positions, frame, token_lists in (
        ("document", train_positions, documents, document_tokens),
        ("line", eligible_train_line_positions, lines, line_tokens),
    ):
        for position in positions:
            row = frame.iloc[int(position)]
            payload = [unit, str(row["source_id"]), int(row["line_idx"]),
                       str(row["variant_type"]), int(row["label"]), token_lists[int(position)]]
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _provenance(state, token_fingerprint, representation, k):
    source = ROOT / "data" / "plcm_v8_all.csv"
    protocol = ROOT / "protocol.json"
    dependencies = ("common.py", "perplexity.py", "y2.py", "oof.py")
    run_config = state.get("run_config", {})
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "source_csv": _relative(source), "source_csv_sha256": file_hash(source),
        "protocol_sha256": file_hash(protocol),
        "code_sha256": {name: file_hash(ROOT / "src" / name) for name in dependencies},
        "tokenizer_versions": run_config.get("versions", {}),
        "tokenizer_settings": run_config.get("tokenization", {}),
        "tokenizer_key": run_config.get("tokenizer_runtime", {}).get("tokenizer_key"),
        "train_tokens_and_labels_sha256": token_fingerprint,
        "seed": SEED, "n_folds": N_FOLDS,
        "stratify": "variant_type within original train source IDs",
        "selected_representation": representation, "selected_k": k,
        "selection_scope": "already fixed by main validation; no OOF reselection",
        "y1_score": "-mean_NLL under fold-train-human article bigram LM",
        "y2_score": "AI-neighbor proportion under fold-fitted selected representation and fixed k",
    }


def _load_fold(folder, fingerprint, expected, fit_ids, lm_ids, hold_ids):
    checkpoint_path = folder / "checkpoint.json"
    metadata_path = folder / "metadata.json"
    if not checkpoint_path.is_file() or not metadata_path.is_file():
        return None
    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("fingerprint") != fingerprint or checkpoint.get("status") != "complete":
            return None
        names = [*FOLD_FILENAMES.values(), "metadata.json"]
        if set(checkpoint.get("artifacts", {})) != set(names):
            return None
        if any(not (folder / name).is_file()
               or file_hash(folder / name) != checkpoint["artifacts"][name] for name in names):
            return None
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("fingerprint") != fingerprint
                or metadata.get("fit_source_ids") != fit_ids
                or metadata.get("lm_human_source_ids") != lm_ids
                or metadata.get("hold_source_ids") != hold_ids):
            return None
        frames = {}
        for name, filename in FOLD_FILENAMES.items():
            frames[name] = _read_scores(folder / filename)
            _validate_scores(frames[name], expected[name], name)
        return frames, metadata
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None


def _save_fold(folder, fingerprint, frames, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    for name, filename in FOLD_FILENAMES.items():
        shared_scores(folder / filename, frames[name], "score")
    write_json(folder / "metadata.json", metadata)
    names = [*FOLD_FILENAMES.values(), "metadata.json"]
    # This is written last.  A partial fold is never accepted on resume.
    write_json(folder / "checkpoint.json", {
        "checkpoint_version": CHECKPOINT_VERSION, "status": "complete",
        "fingerprint": fingerprint,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifacts": {name: file_hash(folder / name) for name in names},
    })


def _ordered_merge(frames, expected, name):
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(list(KEY_FIELDS)).any():
        raise ValueError(f"{name}: a train observation was scored by multiple folds")
    reference = _identity(expected)
    result = reference.merge(combined, on=list(KEY_FIELDS), how="left", validate="one_to_one", sort=False)
    result = result.loc[:, list(SCORE_FIELDS)]
    if len(combined) != len(reference):
        raise ValueError(f"{name}: folds do not cover every expected training observation exactly once")
    _validate_scores(result, expected, name)
    if not (result["split"] == "train").all():
        raise ValueError("OOF train score files must contain original train rows only")
    return result


def _replace_train(base, oof_train, expected, name):
    _validate_scores(base, expected, name)
    result = base.copy()
    train_mask = result["split"] == "train"
    expected_train = expected.loc[expected["split"] == "train"]
    _validate_scores(oof_train, expected_train, name)
    if _keys(result.loc[train_mask]) != _keys(oof_train):
        raise ValueError(f"{name}: training identities differ between base and OOF scores")
    result.loc[train_mask, "score"] = oof_train["score"].to_numpy(dtype=float)
    if not np.array_equal(result.loc[~train_mask, "score"].to_numpy(),
                          base.loc[~train_mask, "score"].to_numpy()):
        raise AssertionError("Original validation/test scores must remain numerically unchanged")
    _validate_scores(result, expected, name)
    return result


def run_oof(state, y2):
    """Produce five-fold train OOF scores and concatenate existing held-out scores.

    No thresholds, representation choices, k choices, performance estimates, or
    combined classifiers are learned here.  Each holdout article and its eligible
    lines are scored only by models that excluded that article from fitting.
    """
    started = time.perf_counter()
    documents, lines = state["documents"], state["lines"]
    document_tokens, line_tokens = state["document_tokens"], state["line_tokens"]
    if len(documents) != 10000 or len(document_tokens) != len(documents) or len(line_tokens) != len(lines):
        raise ValueError("OOF requires the aligned full 10,000-article state")
    if documents["split"].value_counts().to_dict() != {"train": 7000, "validation": 1500, "test": 1500}:
        raise ValueError("OOF must preserve the original 7000/1500/1500 splits")
    if documents["source_id"].astype(str).duplicated().any() or not (documents["line_idx"] == -1).all():
        raise ValueError("OOF requires unique article source IDs and document line_idx=-1")
    if not np.array_equal(documents["label"].to_numpy(dtype=int),
                          (documents["variant_type"] != "human").astype(int)):
        raise ValueError("Document labels must be human=0 and AI-involved=1")
    train_positions = np.flatnonzero(documents["split"].to_numpy() == "train")
    train = documents.iloc[train_positions].reset_index(drop=True)
    if train["variant_type"].value_counts().to_dict() != {variant: 1400 for variant in VARIANTS}:
        raise ValueError("Expected exactly 1,400 original train articles of each variant")
    eligible_mask = lines["eligible"].to_numpy(dtype=bool)
    eligible_lines = lines.loc[eligible_mask]
    if len(eligible_lines) != 151625:
        raise ValueError("Expected exactly 151,625 eligible original lines across all splits")
    eligible_train_line_positions = np.flatnonzero(eligible_mask & (lines["split"].to_numpy() == "train"))

    representation = str(y2["best_representation"])
    selected_rows = [row for row in y2["comparison"] if row["representation"] == representation]
    if len(selected_rows) != 1:
        raise ValueError("Y2 must provide exactly one validation-fixed comparison row for the selected representation")
    k = int(selected_rows[0]["k"])
    if k < 1 or k % 2 != 1 or k > 5600:
        raise ValueError("The validation-fixed selected k must be a valid positive odd fold KNN size")
    if representation not in ("fasttext_mean", "doc2vec_dbow", "tfidf_lsa"):
        raise ValueError("Unsupported validation-selected Y2 representation")
    if "selected_k" in y2 and int(y2["selected_k"][representation]) != k:
        raise ValueError("Y2 selected-k metadata disagrees with its validation comparison")

    token_digest = _token_fingerprint(documents, lines, document_tokens, line_tokens,
                                      train_positions, eligible_train_line_positions)
    provenance = _provenance(state, token_digest, representation, k)
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(train)), train["variant_type"].to_numpy()))
    fold_ids = np.zeros(len(train), dtype=int)
    for fold, (_, hold_local) in enumerate(folds, 1):
        fold_ids[hold_local] = fold
    manifest = train[["source_id", "variant_type", "line_idx", "split", "label"]].copy()
    manifest["fold"] = fold_ids
    if np.any(fold_ids == 0) or not manifest["source_id"].is_unique:
        raise AssertionError("Every original training article must have exactly one held-out fold")
    manifest_path = RESULTS / "oof_fold_manifest.csv"
    write_csv(manifest_path, manifest)

    # Validate held-out base files before spending time on supplemental training.
    expected_all = {"y1_document": documents, "y1_line": eligible_lines, "y2_best_knn": documents}
    base = {}
    base_sha256 = {}
    for name, filename in BASE_FILENAMES.items():
        path = SCORES / filename
        base[name] = _read_scores(path)
        _validate_scores(base[name], expected_all[name], name)
        base_sha256[name] = file_hash(path)

    collected = {name: [] for name in FOLD_FILENAMES}
    fold_metadata = []
    line_source_ids = lines["source_id"].astype(str)
    for fold, (fit_local, hold_local) in enumerate(folds, 1):
        fold_started = time.perf_counter()
        fit_global, hold_global = train_positions[fit_local], train_positions[hold_local]
        fit_docs, hold_docs = documents.iloc[fit_global], documents.iloc[hold_global]
        fit_ids = fit_docs["source_id"].astype(str).tolist()
        hold_ids = hold_docs["source_id"].astype(str).tolist()
        lm_global = fit_global[fit_docs["variant_type"].to_numpy() == "human"]
        lm_ids = documents.iloc[lm_global]["source_id"].astype(str).tolist()
        fit_set, hold_set, lm_set = set(fit_ids), set(hold_ids), set(lm_ids)
        if (len(fit_ids), len(hold_ids), len(lm_ids)) != (5600, 1400, 1120):
            raise ValueError(f"Unexpected fold {fold} sizes")
        if fit_set & hold_set or lm_set & hold_set or not lm_set <= fit_set:
            raise AssertionError("Fold LM/representation fit IDs must exclude all held-out articles")
        if hold_docs["variant_type"].value_counts().to_dict() != {variant: 280 for variant in VARIANTS}:
            raise AssertionError("Each fold must hold out 280 articles of every variant")
        hold_line_mask = (eligible_mask & (lines["split"].to_numpy() == "train")
                          & line_source_ids.isin(hold_set).to_numpy())
        hold_line_positions = np.flatnonzero(hold_line_mask)
        hold_lines = lines.iloc[hold_line_positions]
        expected = {"y1_document": hold_docs, "y1_line": hold_lines, "y2_best_knn": hold_docs}
        fold_provenance = {**provenance, "fold": fold, "fit_source_ids": fit_ids,
                           "lm_human_source_ids": lm_ids, "hold_source_ids": hold_ids}
        fingerprint = _hash_json(fold_provenance)
        folder = RESULTS / "oof_folds" / f"fold_{fold}"
        cached = _load_fold(folder, fingerprint, expected, fit_ids, lm_ids, hold_ids)
        if cached is not None:
            frames, metadata = cached
            print(f"OOF fold {fold}/5: reusing hash-verified completed fold", flush=True)
            metadata = {**metadata, "checkpoint_reused": True}
        else:
            print(f"OOF fold {fold}/5: fitting LM on 1120 human articles and {representation} on 5600 articles", flush=True)
            lm = BigramLanguageModel().fit([document_tokens[int(index)] for index in lm_global])
            document_scores = [lm.score(document_tokens[int(index)])["ai_score"] for index in hold_global]
            line_scores = [lm.score(line_tokens[int(index)])["ai_score"] for index in hold_line_positions]
            frames = {
                "y1_document": _score_frame(hold_docs, document_scores),
                "y1_line": _score_frame(hold_lines, line_scores),
            }
            # A code-dependent tag prevents an older implementation's internal
            # representation cache from surviving a changed outer fold key.
            cache_tag = f"oof_fold{fold}_{fingerprint[:12]}"
            ordered_global = np.concatenate((fit_global, hold_global))
            ordered_ids = fit_ids + hold_ids
            vectors, representation_settings = build_representation(
                representation,
                [document_tokens[int(index)] for index in fit_global],
                [document_tokens[int(index)] for index in ordered_global],
                ordered_ids, cache_tag=cache_tag, train_ids=fit_ids,
                all_splits=["oof_fit"] * len(fit_ids) + ["oof_holdout"] * len(hold_ids),
            )
            knn = knn_scores(vectors[:5600], fit_docs["label"].to_numpy(dtype=int),
                             vectors[5600:], ks=[k])[k]
            frames["y2_best_knn"] = _score_frame(hold_docs, knn)
            for name in frames:
                _validate_scores(frames[name], expected[name], name)
            metadata = {
                "checkpoint_version": CHECKPOINT_VERSION, "fold": fold,
                "fingerprint": fingerprint, "provenance": provenance,
                "n_fit_articles": 5600, "n_holdout_articles": 1400,
                "n_lm_human_articles": 1120, "n_eligible_holdout_lines": len(hold_lines),
                "fit_source_ids": fit_ids, "lm_human_source_ids": lm_ids,
                "hold_source_ids": hold_ids,
                "disjointness": {"fit_hold_overlap_count": 0, "lm_hold_overlap_count": 0,
                                  "lm_subset_of_fit": True, "validation_or_test_used_for_fitting": False},
                "selected_representation": representation, "selected_k": k,
                "representation_settings": representation_settings,
                "representation_cache_tag": cache_tag,
                "representation_input_order": "5600 fold-fit articles followed by 1400 held-out articles",
                "language_model": lm.metadata(),
                "language_model_boundaries": "BOS/EOS per human fit article; independent BOS/EOS for each scored line",
                "line_idx_base": 0,
                "excluded_lines": "unchanged AI lines absent from OOF line scores; original line_idx retained",
                "score_files": {name: _relative(folder / filename) for name, filename in FOLD_FILENAMES.items()},
                "metadata_path": _relative(folder / "metadata.json"),
                "checkpoint_path": _relative(folder / "checkpoint.json"),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "runtime_seconds": time.perf_counter() - fold_started,
                "checkpoint_reused": False,
            }
            _save_fold(folder, fingerprint, frames, metadata)
            del vectors, lm
            print(f"OOF fold {fold}/5: completed and checkpointed", flush=True)
        for name, frame in frames.items():
            collected[name].append(frame)
        fold_metadata.append(metadata)

    expected_train = {"y1_document": documents.iloc[train_positions],
                      "y1_line": lines.iloc[eligible_train_line_positions],
                      "y2_best_knn": documents.iloc[train_positions]}
    train_oof_files, fusion_files, train_counts, fusion_counts = {}, {}, {}, {}
    for name in FOLD_FILENAMES:
        merged = _ordered_merge(collected[name], expected_train[name], name)
        train_path = SCORES / f"{name}_oof_train_scores.csv"
        shared_scores(train_path, merged, "score")
        fusion = _replace_train(base[name], merged, expected_all[name], name)
        fusion_path = SCORES / f"{name}_oof_fusion_scores.csv"
        shared_scores(fusion_path, fusion, "score")
        train_oof_files[name] = _relative(train_path)
        fusion_files[name] = _relative(fusion_path)
        train_counts[name], fusion_counts[name] = len(merged), len(fusion)

    summary = {
        "checkpoint_version": CHECKPOINT_VERSION, "n_train_articles": 7000, "n_folds": N_FOLDS,
        "selected_representation": representation, "selected_k": k, "seed": SEED,
        "fold_manifest": _relative(manifest_path), "fold_manifest_sha256": file_hash(manifest_path),
        "folds": fold_metadata, "provenance": provenance,
        "train_oof_files": train_oof_files, "train_oof_counts": train_counts,
        "fusion_files": fusion_files, "fusion_counts": fusion_counts,
        "original_score_files_sha256": base_sha256,
        "all_scores_have_five_common_columns": list(SCORE_FIELDS),
        "every_train_article_held_out_once": True,
        "validation_test_scores_preserved": True,
        "additional_selection_performed": False, "fusion_model_fitted": False,
        "purpose": "Supplemental train OOF scores for future fusion, not additional representation/k/threshold selection or performance evaluation",
        "score_provenance": "Train rows use fold-fit models (5600 articles; human LM1120); validation/test rows retain main full-train-fit scores (7000 articles; human LM1400). Files combine these provenance modes.",
        "score_scale_caution": "Y1 -mean_NLL is not a calibrated probability; fold vocabularies and counts differ, so raw PPL/NLL scales are not cross-fold calibrated. Y2 is an uncalibrated AI-neighbor vote proportion. Do not directly average these scores.",
        "heldout_policy": "Original validation/test scores are retained without reselection or recomputation; no validation/test article enters OOF fold fitting",
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(RESULTS / "oof_summary.json", summary)
    print(f"OOF completed: 7000 train articles held out once; {summary['runtime_seconds']:.1f}s", flush=True)
    return summary
