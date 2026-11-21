"""Y2: train-only document representations and validation-selected cosine KNN.

``build_representation`` and ``knn_scores`` are reusable by a separate OOF
runner.  This module never makes OOF scores itself.  Its ordinary train scores
exclude self-neighbors but retain representations fitted on the whole train.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from common import (ROOT, RESULTS, SCORES, SEED, VARIANTS, document_variant_metrics,
                    metrics, shared_scores, stable_hash, write_csv, write_json)


REPRESENTATIONS = ("fasttext_mean", "doc2vec_dbow", "tfidf_lsa")
K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31)
DISTANCE_QUERY_CHUNK = 256
CHECKPOINT_VERSION = "full_y2_representations_v1"
CONFIGS = {
    "fasttext_mean": {"vector_size": 100, "window": 5, "min_count": 5,
                      "sg": 1, "epochs": 5, "workers": 1, "min_n": 2,
                      "max_n": 4, "bucket": 200000},
    "doc2vec_dbow": {"vector_size": 100, "dm": 0, "dbow_words": 0,
                     "min_count": 5, "epochs": 20, "workers": 1,
                     "infer_epochs": 50},
    "tfidf_lsa": {"requested_components": 100, "ngram_range": [1, 2],
                  "min_df": 2, "max_df": 1.0, "sublinear_tf": True,
                  "n_iter": 7, "norm": "l2"},
}


def _identity(value):
    """A named tokenizer remains pickleable in the TF-IDF checkpoint."""
    return value


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_fingerprint(token_lists, ids):
    digest = hashlib.sha256()
    for sid, tokens in zip(ids, token_lists, strict=True):
        encoded = json.dumps([str(sid), list(tokens)], ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _runtime_fingerprint():
    return {"python": ".".join(map(str, sys.version_info[:2])),
            **{name: importlib.metadata.version(name)
               for name in ("numpy", "scipy", "scikit-learn", "gensim", "joblib")}}


def _paths(name, cache_tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(cache_tag)):
        raise ValueError("cache_tag must contain only ASCII letters, digits, '_' or '-'")
    model_dir = ROOT / "models" if cache_tag == "full" else ROOT / "models" / "checkpoints" / cache_tag
    vector_dir = RESULTS if cache_tag == "full" else RESULTS / "checkpoints" / cache_tag
    model_dir.mkdir(parents=True, exist_ok=True)
    vector_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".joblib" if name == "tfidf_lsa" else ".model"
    return {"model": model_dir / f"{name}{suffix}",
            "model_meta": model_dir / f"{name}.checkpoint.json",
            "vectors": vector_dir / f"vectors_{name}.npz",
            "vector_meta": vector_dir / f"vectors_{name}.checkpoint.json"}


def _load_vector_checkpoint(paths, fingerprint, source_ids, all_splits):
    if not paths["vector_meta"].is_file() or not paths["vectors"].is_file():
        return None
    try:
        metadata = json.loads(paths["vector_meta"].read_text(encoding="utf-8"))
        if metadata["fingerprint"] != fingerprint or metadata["sha256"] != _file_hash(paths["vectors"]):
            return None
        with np.load(paths["vectors"], allow_pickle=False) as archive:
            vectors = archive["vectors"].copy()
            if archive["source_ids"].tolist() != source_ids or archive["split"].tolist() != all_splits:
                return None
        if vectors.shape != (len(source_ids), 100) or not np.isfinite(vectors).all():
            return None
        lengths = np.linalg.norm(vectors, axis=1)
        if not np.all(np.isclose(lengths, 1, atol=2e-5) | (lengths == 0)):
            return None
        settings = dict(metadata["settings"])
        settings["vector_checkpoint_reused"] = True
        return vectors, settings
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None


def _load_model_checkpoint(name, paths, fingerprint):
    if not paths["model_meta"].is_file() or not paths["model"].is_file():
        return None
    try:
        metadata = json.loads(paths["model_meta"].read_text(encoding="utf-8"))
        if metadata["fingerprint"] != fingerprint or metadata["sha256"] != _file_hash(paths["model"]):
            return None
        if name == "tfidf_lsa":
            model = joblib.load(paths["model"])
        else:
            from gensim.models import Doc2Vec, FastText
            model = (FastText if name == "fasttext_mean" else Doc2Vec).load(str(paths["model"]))
        return model, dict(metadata["settings"])
    except (OSError, ValueError, KeyError, TypeError, EOFError, ImportError):
        return None


def _save_model_checkpoint(name, paths, fingerprint, model, settings):
    stage = paths["model"].with_suffix(paths["model"].suffix + ".tmp")
    if name == "tfidf_lsa":
        joblib.dump(model, stage, compress=0)
    else:
        # A single file makes the atomic rename and hash cover all large arrays.
        model.save(str(stage), separately=[], sep_limit=sys.maxsize)
    stage.replace(paths["model"])
    write_json(paths["model_meta"], {"fingerprint": fingerprint,
               "sha256": _file_hash(paths["model"]), "settings": settings})


def _save_vector_checkpoint(paths, fingerprint, vectors, source_ids, all_splits, settings):
    stage = paths["vectors"].with_suffix(".npz.tmp")
    with stage.open("wb") as handle:
        np.savez_compressed(handle, vectors=vectors,
                            source_ids=np.asarray(source_ids, dtype=str),
                            split=np.asarray(all_splits, dtype=str))
    stage.replace(paths["vectors"])
    write_json(paths["vector_meta"], {"fingerprint": fingerprint,
               "sha256": _file_hash(paths["vectors"]), "settings": settings})


def _fit_representation(name, train_tokens, train_ids):
    start = time.perf_counter()
    config = dict(CONFIGS[name])
    if name == "fasttext_mean":
        from gensim.models import FastText
        model = FastText(sentences=train_tokens, **config, seed=SEED, hashfxn=stable_hash)
        extra = {"vocab_size": len(model.wv),
                 "oov_strategy": "All tokens retained; FastText constructs OOV subword vectors",
                 "averaging": "unweighted token mean, including repeated tokens",
                 "bucket_policy": "200000 fixed before execution as a memory compromise"}
    elif name == "doc2vec_dbow":
        from gensim.models import Doc2Vec
        from gensim.models.doc2vec import TaggedDocument
        tagged = [TaggedDocument(words=tokens, tags=[str(sid)])
                  for sid, tokens in zip(train_ids, train_tokens, strict=True)]
        fit_config = {key: value for key, value in config.items() if key != "infer_epochs"}
        model = Doc2Vec(documents=tagged, **fit_config, seed=SEED, hashfxn=stable_hash)
        extra = {"vocab_size": len(model.wv), "inference_all_splits": True,
                 "inference_seed": "stable_hash(seed:source_id), reset for each inference",
                 "infer_alpha": .025, "infer_min_alpha": .0001}
    else:
        vectorizer = TfidfVectorizer(analyzer="word", tokenizer=_identity, preprocessor=None,
                                    token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                    min_df=2, max_df=1.0, sublinear_tf=True, norm="l2")
        matrix = vectorizer.fit_transform(train_tokens)
        if min(matrix.shape) <= 100:
            raise ValueError(f"Full Y2 requires at least 101 train rows/features for 100D LSA: {matrix.shape}")
        svd = TruncatedSVD(n_components=100, n_iter=7, random_state=SEED)
        with threadpool_limits(limits=1):
            svd.fit(matrix)
        model = (vectorizer, svd)
        extra = {"actual_components": 100, "n_train": len(train_tokens),
                 "n_features": int(matrix.shape[1]),
                 "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum())}
    return model, {**config, **extra, "fit_seconds": time.perf_counter() - start}


def _transform_representation(name, model, all_tokens, all_ids):
    if name == "fasttext_mean":
        # Cache repeated token lookups without dropping OOV words.
        token_vectors = {}
        vectors = np.zeros((len(all_tokens), 100), dtype=np.float32)
        for index, tokens in enumerate(all_tokens):
            values = []
            for token in tokens:
                value = token_vectors.get(token)
                if value is None:
                    value = model.wv[token]
                    token_vectors[token] = value
                values.append(value)
            if values:
                vectors[index] = np.mean(values, axis=0, dtype=np.float64)
    elif name == "doc2vec_dbow":
        vectors = np.zeros((len(all_tokens), 100), dtype=np.float32)
        for index, (tokens, sid) in enumerate(zip(all_tokens, all_ids, strict=True)):
            model.random.seed(stable_hash(f"{SEED}:{sid}") % (2**32 - 1))
            vectors[index] = model.infer_vector(tokens, alpha=.025, min_alpha=.0001, epochs=50)
    else:
        vectorizer, svd = model
        with threadpool_limits(limits=1):
            vectors = svd.transform(vectorizer.transform(all_tokens))
    vectors = normalize(np.asarray(vectors, dtype=np.float32), norm="l2", copy=False)
    if vectors.shape != (len(all_tokens), 100) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid {name} document vectors")
    return vectors


def build_representation(name, train_tokens, all_tokens, all_ids, cache_tag="full", *,
                         train_ids=None, all_splits=None):
    """Fit only ``train_tokens``; transform all inputs, with exact cache checks.

    Return ``(L2-normalized float32 matrix, settings)``.  A separate OOF runner
    should supply a distinct cache_tag per fold and the actual fold train_ids.
    No labels, validation metrics, or test metrics enter representation fitting.
    """
    if name not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {name}")
    all_ids = [str(value) for value in all_ids]
    train_ids = ([str(value) for value in train_ids] if train_ids is not None
                 else [f"train_{index}" for index in range(len(train_tokens))])
    all_splits = ([str(value) for value in all_splits] if all_splits is not None
                  else ["unspecified"] * len(all_ids))
    if not train_tokens or len(train_ids) != len(train_tokens):
        raise ValueError("Nonempty aligned train_tokens/train_ids required")
    if len(all_tokens) != len(all_ids) or len(all_ids) != len(all_splits):
        raise ValueError("all_tokens/all_ids/all_splits must align")
    if len(set(all_ids)) != len(all_ids) or len(set(train_ids)) != len(train_ids):
        raise ValueError("Representation inputs require unique source IDs")
    if any(not tokens for tokens in train_tokens) or any(not tokens for tokens in all_tokens):
        raise ValueError("Representation inputs must contain nonempty token sequences")
    provenance = {"checkpoint_version": CHECKPOINT_VERSION, "representation": name,
                  "seed": SEED, "config": CONFIGS[name], "versions": _runtime_fingerprint(),
                  "implementation_sha256": _file_hash(Path(__file__)),
                  "common_sha256": _file_hash(ROOT / "src" / "common.py"),
                  "training_tokens_sha256": _token_fingerprint(train_tokens, train_ids)}
    model_fingerprint = _hash_json(provenance)
    vector_fingerprint = _hash_json({"model_fingerprint": model_fingerprint,
        "all_tokens_sha256": _token_fingerprint(all_tokens, all_ids), "split": all_splits,
        "postprocessing": "unweighted mean/inference/SVD; L2; float32"})
    paths = _paths(name, cache_tag)
    cached = _load_vector_checkpoint(paths, vector_fingerprint, all_ids, all_splits)
    if cached is not None:
        print(f"Y2 {cache_tag} | {name}: reusing verified vectors", flush=True)
        return cached
    cached_model = _load_model_checkpoint(name, paths, model_fingerprint)
    if cached_model is None:
        print(f"Y2 {cache_tag} | {name}: fitting on {len(train_tokens)} train articles", flush=True)
        model, settings = _fit_representation(name, train_tokens, train_ids)
        _save_model_checkpoint(name, paths, model_fingerprint, model, settings)
        model_reused = False
    else:
        print(f"Y2 {cache_tag} | {name}: reusing verified train model", flush=True)
        model, settings = cached_model
        model_reused = True
    print(f"Y2 {cache_tag} | {name}: transforming {len(all_tokens)} articles", flush=True)
    start = time.perf_counter()
    vectors = _transform_representation(name, model, all_tokens, all_ids)
    settings.update({"transform_seconds": time.perf_counter() - start,
        "zero_vector_count": int((np.linalg.norm(vectors, axis=1) == 0).sum()),
        "n_train": len(train_tokens), "n_documents": len(all_tokens),
        "normalization": "L2", "storage_dtype": "float32", "fit_scope": "train_tokens only",
        "training_tokens_sha256": provenance["training_tokens_sha256"],
        "model_fingerprint": model_fingerprint, "vector_fingerprint": vector_fingerprint,
        "model_checkpoint_reused": model_reused, "vector_checkpoint_reused": False,
        "model_path": str(paths["model"].relative_to(ROOT)),
        "vector_path": str(paths["vectors"].relative_to(ROOT)), "cache_tag": cache_tag})
    _save_vector_checkpoint(paths, vector_fingerprint, vectors, all_ids, all_splits, settings)
    print(f"Y2 {cache_tag} | {name}: vectors ready ({vectors.shape[0]} x 100)", flush=True)
    return vectors, settings


def knn_scores(train_vectors, train_labels, query_vectors, ks, exclude_self=False):
    """Return {k: AI-neighbor proportion}, querying max(k) once per 256 rows.

    The fixed class rule is AI=1 iff score > 0.5; every allowed k is odd.
    exclude_self=True requires queries to be the same ordered train matrix.
    This removes the reference row, without claiming an OOF representation.
    """
    train_vectors = np.asarray(train_vectors)
    query_vectors = np.asarray(query_vectors)
    train_labels = np.asarray(train_labels, dtype=int)
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or any(k < 1 or k % 2 != 1 for k in ks):
        raise ValueError("KNN requires positive odd k values")
    if train_vectors.ndim != 2 or query_vectors.ndim != 2 or train_vectors.shape[1] != query_vectors.shape[1]:
        raise ValueError("KNN matrices must have matching feature dimensions")
    if len(train_vectors) != len(train_labels) or not np.isin(train_labels, [0, 1]).all():
        raise ValueError("KNN train labels must be aligned and binary")
    if not np.isfinite(train_vectors).all() or not np.isfinite(query_vectors).all():
        raise ValueError("KNN vectors must be finite")
    count = max(ks) + int(exclude_self)
    if count > len(train_vectors):
        raise ValueError("Not enough train articles for requested k")
    if exclude_self and (train_vectors.shape != query_vectors.shape or not np.array_equal(train_vectors, query_vectors)):
        raise ValueError("Self exclusion requires the same ordered train matrix")
    model = KNeighborsClassifier(n_neighbors=count, metric="cosine", algorithm="brute",
                                weights="uniform", n_jobs=1).fit(train_vectors, train_labels)
    result = {k: np.empty(len(query_vectors), dtype=float) for k in ks}
    with threadpool_limits(limits=1):
        for start in range(0, len(query_vectors), DISTANCE_QUERY_CHUNK):
            stop = min(start + DISTANCE_QUERY_CHUNK, len(query_vectors))
            indices = model.kneighbors(query_vectors[start:stop], n_neighbors=count,
                                       return_distance=False)
            if exclude_self:
                indices = np.asarray([matches[matches != index][:max(ks)]
                                      for index, matches in enumerate(indices, start=start)])
            prefix = np.cumsum(train_labels[indices], axis=1, dtype=np.int64)
            for k in ks:
                result[k][start:stop] = prefix[:, k - 1] / float(k)
    return result


def _auc_sort(value):
    return float(value) if value is not None else float("-inf")


def run_y2(state):
    """Run the fixed full Y2 protocol and populate state['representations']."""
    docs = state["documents"]
    tokens = state["document_tokens"]
    required = {"source_id", "variant_type", "line_idx", "split", "label"}
    if not required <= set(docs.columns) or len(docs) != 10000 or len(tokens) != len(docs):
        raise ValueError("Full Y2 requires aligned 10000-article documents/document_tokens")
    if docs["source_id"].astype(str).duplicated().any() or not (docs["line_idx"] == -1).all():
        raise ValueError("Full Y2 requires unique source IDs and document line_idx=-1")
    if docs["split"].value_counts().to_dict() != {"train": 7000, "validation": 1500, "test": 1500}:
        raise ValueError("Full Y2 requires original 7000/1500/1500 split sizes")
    if not np.array_equal(docs["label"].to_numpy(dtype=int), (docs["variant_type"] != "human").astype(int)):
        raise ValueError("Document labels must be human=0, other variants=1")
    train_idx = np.flatnonzero(docs["split"] == "train")
    val_idx = np.flatnonzero(docs["split"] == "validation")
    test_idx = np.flatnonzero(docs["split"] == "test")
    labels = docs["label"].to_numpy(dtype=int)
    train_labels, val_labels = labels[train_idx], labels[val_idx]
    source_ids = docs["source_id"].astype(str).tolist()
    train_ids = docs.iloc[train_idx]["source_id"].astype(str).tolist()
    train_tokens = [tokens[index] for index in train_idx]
    representations, settings, comparisons, grid = {}, {}, [], []
    validation_scores, best_per_rep = {}, {}
    for name in REPRESENTATIONS:
        vectors, config = build_representation(name, train_tokens, tokens, source_ids,
            cache_tag="full", train_ids=train_ids, all_splits=docs["split"].tolist())
        representations[name], settings[name] = vectors, config
        print(f"Y2 {name}: validation neighbors once for k<=31", flush=True)
        scores_by_k = knn_scores(vectors[train_idx], train_labels, vectors[val_idx], K_VALUES)
        candidates = []
        for k in K_VALUES:
            scores = scores_by_k[k]
            value = {"experiment_id": "Y2", "representation": name, "k": k,
                     **metrics(val_labels, (scores > .5).astype(int), scores)}
            candidates.append(value)
            grid.append(value)
        best = max(candidates, key=lambda value: (value["macro_f1"], _auc_sort(value["auroc"]), -value["k"]))
        best_per_rep[name] = best
        validation_scores[name] = scores_by_k[best["k"]]
        comparisons.append({"experiment_id": "Y2", "representation": name, "dimension": 100,
                            "k": best["k"], "val_macro_f1": best["macro_f1"], "val_auroc": best["auroc"]})

    # Persist the complete validation decision before querying any test labels.
    winner = max(comparisons, key=lambda value: (value["val_macro_f1"], _auc_sort(value["val_auroc"]),
                 -REPRESENTATIONS.index(value["representation"])))["representation"]
    selection = {"representations": settings, "k_candidates": list(K_VALUES),
        "classifier": "KNeighborsClassifier, cosine, uniform, brute, n_jobs=1",
        "prediction_rule": "AI=1 iff AI-neighbor proportion >0.5; every k is odd",
        "distance_query_chunk": DISTANCE_QUERY_CHUNK,
        "neighbor_computation": "One max-k validation query per 256-row chunk; prefix votes for every candidate",
        "selection": "validation macro_f1, then AUROC, then smaller k; representation ties fixed order",
        "representation_tie_order": list(REPRESENTATIONS), "best_representation": winner,
        "selected_k": {name: int(best_per_rep[name]["k"]) for name in REPRESENTATIONS},
        "train_source_ids": train_ids, "frozen_before_test": True,
        "train_scores": "self excluded from neighbors; representation fitted on all train, not out-of-fold",
        "test_policy": "All three validation-fixed representations reported; no test-based reselection"}
    write_csv(RESULTS / "y2_validation_grid.csv", grid)
    write_csv(RESULTS / "y2_comparison.csv", comparisons)
    write_json(RESULTS / "y2_settings.json", selection)
    print(f"Y2 frozen selection: {winner}, k={best_per_rep[winner]['k']}", flush=True)

    tests, diagnostics, all_details = [], [], {}
    for name, vectors in representations.items():
        k = int(best_per_rep[name]["k"])
        print(f"Y2 {name}: fixed test query and leave-self-out train scores (k={k})", flush=True)
        test_scores = knn_scores(vectors[train_idx], train_labels, vectors[test_idx], [k])[k]
        test_predictions = (test_scores > .5).astype(int)
        tests.append({"experiment_id": "Y2", "representation": name, "k": k, "dimension": 100,
                      **metrics(labels[test_idx], test_predictions, test_scores)})
        scores = np.empty(len(docs), dtype=float)
        scores[train_idx] = knn_scores(vectors[train_idx], train_labels, vectors[train_idx], [k], exclude_self=True)[k]
        scores[val_idx] = validation_scores[name]
        scores[test_idx] = test_scores
        frame = docs[["source_id", "variant_type", "line_idx", "split", "label"]].copy()
        frame["ai_probability"] = scores
        frame["prediction"] = (scores > .5).astype(int)
        frame["score_mode"] = np.where(frame["split"] == "train", "leave_self_out_neighbors_not_oof", "heldout")
        shared_scores(SCORES / f"y2_{name}_scores.csv", frame, "ai_probability")
        write_csv(SCORES / f"y2_{name}_details.csv", frame)
        all_details[name] = frame
        for split in ("validation", "test"):
            mask = frame["split"].to_numpy() == split
            for row in document_variant_metrics(frame.loc[mask], frame.loc[mask, "prediction"].to_numpy(),
                                                scores[mask], split):
                diagnostics.append({"experiment_id": "Y2", "representation": name, "k": k, **row})
    shared_scores(SCORES / "y2_best_knn_scores.csv", all_details[winner], "ai_probability")
    write_csv(RESULTS / "y2_test.csv", tests)
    write_csv(RESULTS / "y2_document_by_variant.csv", diagnostics)
    write_csv(RESULTS / "y2_document_test_by_variant.csv", [row for row in diagnostics if row["split"] == "test"])
    result = {"comparison": comparisons, "test": tests, "best_representation": winner,
              "settings": settings, "seed": SEED, "by_variant": diagnostics,
              "selected_k": selection["selected_k"], "frozen_before_test": True,
              "train_scores_are_oof": False}
    write_json(RESULTS / "y2_summary.json", result)
    state["representations"] = representations
    return result
