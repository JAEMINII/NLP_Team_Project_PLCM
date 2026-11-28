"""Load the unchanged full PLCM v8 data and resumably tokenize with Okt.

Only ``prepare_data`` starts tokenization.  Running this module with
``--validate-only`` checks/extracts the four original CSV files without Java,
language-model fitting, embeddings, or classification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 20261119
SPLITS = ("train", "validation", "test")
VARIANTS = ("human", "full", "front", "middle", "end")
EXPECTED_COUNTS = {"all": 10000, "train": 7000, "validation": 1500, "test": 1500}
ORIGINAL_COLUMNS = (
    "source_id", "source_split", "variant_type", "source_category", "length_bin",
    "source_publish_date", "source_title", "text", "line_labels", "num_lines",
    "ai_line_count", "mask_start_sentence_idx", "mask_end_sentence_idx_exclusive",
    "unchanged_ai_line_indices", "qc_flags", "generation_assignee",
    "generator_provider", "generator_model_id", "prompt_template_id",
    "generation_settings", "quality_status", "quality_note", "preprocess_version",
)
TOKEN_SETTINGS = {
    "analyzer": "Okt.pos", "norm": False, "stem": False, "all_pos": True,
    "remove_punctuation": False, "stopwords": [],
    "sequence_unit": "each original line is tokenized independently",
    "document_tokens": "concatenate the article's line token lists, in original order",
    "cache_schema_version": 1,
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                     encoding="utf-8")
    stage.replace(path)


def version_info():
    names = ("numpy", "scipy", "pandas", "scikit-learn", "gensim", "konlpy",
             "JPype1", "matplotlib", "nbformat", "nbclient", "ipykernel")
    versions = {"python": sys.version.split()[0], "python_cache_tag": sys.implementation.cache_tag}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _find_zip(zip_path=None):
    if zip_path is not None or os.environ.get("DATASET_ZIP"):
        explicit = Path(zip_path or os.environ["DATASET_ZIP"]).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Dataset ZIP does not exist: {explicit}")
        return explicit
    candidates = (DATA / "source.zip", ROOT / "DATASET-20261119T054025Z-1-001.zip",
                  Path.home() / "Downloads" / "DATASET-20261119T054025Z-1-001.zip")
    return next((path for path in candidates if path.is_file()), None)


def ensure_dataset(zip_path=None):
    """Copy only the four checked archive members, preserving their exact bytes.

    Existing files must match the supplied archive; edited input files are never
    silently overwritten.  A portable project may instead contain all four CSVs
    already, in which case their complete schema/content is validated below.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    archive_path = _find_zip(zip_path)
    provenance = {"archive": None, "csvs": {}}
    if archive_path is None:
        missing = [name for name in EXPECTED_COUNTS if not (DATA / f"plcm_v8_{name}.csv").is_file()]
        if missing:
            raise FileNotFoundError("Set DATASET_ZIP to the supplied archive, or put its four "
                                    f"original CSVs in {DATA}. Missing: {missing}")
    else:
        provenance["archive"] = {"path": str(archive_path), "bytes": archive_path.stat().st_size,
                                 "sha256": _sha256(archive_path)}
        with zipfile.ZipFile(archive_path) as archive:
            members = {}
            # Check every member, even though only the four named CSVs are read.
            for member in archive.infolist():
                name = member.filename.replace("\\", "/")
                relative = PurePosixPath(name)
                if (relative.is_absolute() or ".." in relative.parts or
                        any(":" in part for part in relative.parts) or
                        stat.S_ISLNK(member.external_attr >> 16)):
                    raise ValueError(f"Unsafe ZIP member: {member.filename}")
                target = (DATA / Path(*relative.parts)).resolve()
                if not target.is_relative_to(DATA.resolve()):
                    raise ValueError(f"ZIP member escapes data directory: {member.filename}")
                if member.is_dir():
                    continue
                for split in EXPECTED_COUNTS:
                    if relative.name == f"plcm_v8_{split}.csv":
                        if split in members:
                            raise ValueError(f"Duplicate dataset member for {split}")
                        if member.file_size > 150 * 1024 * 1024:
                            raise ValueError(f"Unexpectedly large dataset CSV: {member.filename}")
                        members[split] = member
            if set(members) != set(EXPECTED_COUNTS):
                raise ValueError("Archive must contain all/train/validation/test original CSV files")
            for split, member in members.items():
                raw = archive.read(member)  # zipfile also checks the member CRC.
                digest = hashlib.sha256(raw).hexdigest()
                target = DATA / f"plcm_v8_{split}.csv"
                if target.exists():
                    if _sha256(target) != digest:
                        raise ValueError(f"Existing input CSV differs from supplied archive: {target}")
                else:
                    stage = target.with_suffix(".csv.extracting")
                    stage.write_bytes(raw)
                    stage.replace(target)
                provenance["csvs"][split] = {"archive_member": member.filename,
                                              "sha256": digest, "bytes": len(raw)}
    for split in EXPECTED_COUNTS:
        path = DATA / f"plcm_v8_{split}.csv"
        provenance["csvs"].setdefault(split, {"sha256": _sha256(path), "bytes": path.stat().st_size})
        provenance["csvs"][split]["path"] = str(path)
    return provenance


def _parse_row(record):
    sid = record["source_id"]
    texts = record["text"].splitlines()
    try:
        labels = json.loads(record["line_labels"])
        unchanged = json.loads(record["unchanged_ai_line_indices"])
        expected_lines = int(record["num_lines"])
        expected_ai = int(record["ai_line_count"])
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid line metadata for {sid}") from error
    if not isinstance(labels, list) or not isinstance(unchanged, list):
        raise ValueError(f"Line labels/unchanged indices must be JSON lists: {sid}")
    if not texts or len(texts) != len(labels) or len(texts) != expected_lines:
        raise ValueError(f"Body/line_labels/num_lines disagree: {sid}")
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError(f"Line labels must be integer 0/1: {sid}")
    if any(not text.strip() for text in texts):
        raise ValueError(f"Empty article line: {sid}")
    if sum(labels) != expected_ai:
        raise ValueError(f"ai_line_count disagrees with line labels: {sid}")
    if any(type(index) is not int for index in unchanged) or len(unchanged) != len(set(unchanged)):
        raise ValueError(f"Unchanged indices must be distinct integers: {sid}")
    if any(not 0 <= index < len(texts) or labels[index] != 1 for index in unchanged):
        raise ValueError(f"Unchanged indices must point to AI-labelled 0-based lines: {sid}")
    if record["variant_type"] == "human" and any(labels):
        raise ValueError(f"Human article has AI-labelled lines: {sid}")
    if record["variant_type"] == "full" and not all(labels):
        raise ValueError(f"Full-rewrite article has human-labelled lines: {sid}")
    return texts, labels, unchanged


def validate_dataset_frames(frames):
    """Validate all original cells and source-id split membership; return report."""
    if set(frames) != set(EXPECTED_COUNTS):
        raise ValueError("Expected exactly all/train/validation/test frames")
    split_ids = {}
    details = {}
    for split, expected_count in EXPECTED_COUNTS.items():
        table = frames[split]
        if tuple(table.columns) != ORIGINAL_COLUMNS:
            raise ValueError(f"Original 23-column schema/order changed: {split}")
        if len(table) != expected_count or table["source_id"].nunique() != expected_count:
            raise ValueError(f"Unexpected row/unique source_id counts: {split}")
        if (table["source_id"] == "").any() or not table["source_split"].isin(SPLITS).all():
            raise ValueError(f"Empty ID or invalid source_split: {split}")
        if not table["variant_type"].isin(VARIANTS).all():
            raise ValueError(f"Unknown variant_type: {split}")
        if split != "all" and set(table["source_split"]) != {split}:
            raise ValueError(f"source_split does not match input filename: {split}")
        split_ids[split] = set(table["source_id"])
        line_count = ai_count = excluded_count = 0
        for record in table.to_dict("records"):
            texts, labels, unchanged = _parse_row(record)
            line_count += len(texts)
            ai_count += sum(labels)
            excluded_count += len(unchanged)
        details[split] = {"rows": len(table), "unique_source_ids": table["source_id"].nunique(),
                          "n_lines_total": line_count, "n_lines_ai": ai_count,
                          "n_lines_human": line_count - ai_count,
                          "n_lines_excluded": excluded_count,
                          "n_lines_eligible": line_count - excluded_count,
                          "variant_type": table["variant_type"].value_counts().to_dict(),
                          "quality_status": table["quality_status"].value_counts(dropna=False).to_dict()}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if split_ids[left] & split_ids[right]:
                raise ValueError(f"source_id leakage between {left} and {right}")
    if set.union(*(split_ids[split] for split in SPLITS)) != split_ids["all"]:
        raise ValueError("Split ID union differs from all dataset")
    original = frames["all"].set_index("source_id", drop=False)
    for split in SPLITS:
        table = frames[split]
        expected = original.loc[table["source_id"].tolist()].reset_index(drop=True)
        if not expected.equals(table.reset_index(drop=True)):
            raise ValueError(f"Original cell values differ between all and {split}")
    all_frame = frames["all"]
    return {"checked_at": _now(), "seed": SEED, "n_documents": len(all_frame),
            "schema": {"columns": list(ORIGINAL_COLUMNS), "column_count": len(ORIGINAL_COLUMNS)},
            "integrity": {"disjoint_source_ids": True, "union_equals_all": True,
                          "all_cell_values_match": True, "all_line_metadata_valid": True},
            "line_idx_base": 0, "unchanged_input_index_base": 0,
            "quality_filter_applied": False,
            "quality_policy": "Retain supplied rows and quality flags without edits or automatic filtering",
            "splits": details,
            "distributions": {column: all_frame[column].value_counts(dropna=False).to_dict()
                              for column in ("source_split", "variant_type", "generation_assignee",
                                             "generator_model_id", "source_category", "length_bin",
                                             "quality_status", "qc_flags")},
            "warnings": ["Original quality_status and qc_flags are retained; this run does not approve or rewrite source data."]}


def load_dataset(zip_path=None):
    """Extract/validate input without starting tokenization or an experiment."""
    provenance = ensure_dataset(zip_path)
    frames = {split: pd.read_csv(DATA / f"plcm_v8_{split}.csv", dtype=str,
                                keep_default_na=False, encoding="utf-8-sig")
              for split in EXPECTED_COUNTS}
    report = validate_dataset_frames(frames)
    report["input"] = provenance
    _write_json(DATA / "dataset_report.json", report)
    return frames, report


def _package_directory(name):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        raise ImportError(f"Required package is missing: {name}; run prepare_environment.py")
    return Path(spec.origin).resolve().parent


def _jre_details():
    roots = (ROOT, ROOT.parent / "plcm_v8_pilot_1pct")
    for project in roots:
        path_file = project / "runtime" / "java_path.txt"
        possible = []
        if path_file.is_file():
            value = Path(path_file.read_text(encoding="utf-8").strip())
            possible.append(value if value.is_absolute() else project / value)
        possible.extend(sorted((project / "runtime" / "java").rglob("jvm.dll")))
        path = next((item.resolve() for item in possible if item.is_file()), None)
        if path is not None:
            jre_root = path.parents[2]
            release = jre_root / "release"
            return {"source_project": str(project), "jvm_path": str(path),
                    "jre_root": str(jre_root), "jvm_sha256": _sha256(path),
                    "release_sha256": _sha256(release) if release.is_file() else None,
                    "release": release.read_text(encoding="utf-8") if release.is_file() else None}
    raise FileNotFoundError("No usable local jvm.dll. Run prepare_environment.py to prepare Java 17.")


def tokenizer_runtime():
    """Describe actual package/JRE locations without importing or starting JPype."""
    konlpy = _package_directory("konlpy")
    jpype = _package_directory("jpype")
    native_spec = importlib.util.find_spec("_jpype")
    if native_spec is None or native_spec.origin is None:
        raise ImportError("JPype native extension _jpype is missing")
    native = Path(native_spec.origin).resolve()
    jar = next((path for path in (native.parent / "org.jpype.jar", jpype.parent / "org.jpype.jar")
                if path.is_file()), None)
    if jar is None:
        raise FileNotFoundError("The installed JPype package is missing org.jpype.jar")
    jars = {str(path.relative_to(konlpy)): _sha256(path)
            for path in sorted((konlpy / "java").rglob("*.jar"))}
    if not jars:
        raise FileNotFoundError("The installed KoNLPy package has no Java jars")
    runtime = {"settings": TOKEN_SETTINGS, "python_cache_tag": sys.implementation.cache_tag,
               "konlpy_version": importlib.metadata.version("konlpy"),
               "jpype_version": importlib.metadata.version("JPype1"),
               "konlpy_path": str(konlpy), "jpype_path": str(jpype),
               "native_path": str(native), "native_sha256": _sha256(native),
               "jpype_jar_path": str(jar), "jpype_jar_sha256": _sha256(jar),
               "konlpy_jars": jars, "java": _jre_details()}
    # Paths are provenance, while versions/content hashes are the cache contract.
    key_fields = {key: value for key, value in runtime.items() if not key.endswith("_path")}
    key_fields["java"] = {key: runtime["java"][key]
                          for key in ("jvm_sha256", "release_sha256")}
    runtime["tokenizer_key"] = _json_key(key_fields)
    return runtime


def _ascii_temp_root():
    candidate = Path(os.environ.get("PLCM_ASCII_CACHE", tempfile.gettempdir())).resolve()
    if str(candidate).isascii():
        return candidate
    if os.name == "nt" and candidate.is_dir():
        import ctypes
        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(str(candidate), buffer, len(buffer))
        if length and buffer.value.isascii():
            return Path(buffer.value)
    raise RuntimeError("JPype needs an ASCII temporary path on Windows. Set PLCM_ASCII_CACHE "
                       "to an existing writable ASCII path and restart the kernel.")


def make_okt(runtime=None):
    """Locate real installed packages and version native ASCII copies on Windows."""
    runtime = runtime or tokenizer_runtime()
    jvm = Path(runtime["java"]["jvm_path"])
    source_paths = [runtime[name] for name in ("konlpy_path", "jpype_path", "native_path")]
    source_paths.append(str(jvm))
    if os.name == "nt" and any(not str(path).isascii() for path in source_paths):
        cache = _ascii_temp_root() / f"plcm_full_okt_{runtime['tokenizer_key'][:20]}"
        python_cache = cache / "python"
        ready = cache / "ready.json"
        targets = [python_cache / "konlpy", python_cache / "jpype",
                   python_cache / Path(runtime["native_path"]).name,
                   python_cache / "org.jpype.jar", cache / "java" / "bin" / "server" / "jvm.dll"]
        if not ready.is_file() or not all(target.exists() for target in targets):
            python_cache.mkdir(parents=True, exist_ok=True)
            for name in ("konlpy", "jpype"):
                shutil.copytree(runtime[f"{name}_path"], python_cache / name, dirs_exist_ok=True)
            shutil.copy2(runtime["native_path"], targets[2])
            shutil.copy2(runtime["jpype_jar_path"], targets[3])
            shutil.copytree(runtime["java"]["jre_root"], cache / "java", dirs_exist_ok=True)
            _write_json(ready, {"tokenizer_key": runtime["tokenizer_key"], "copied_at": _now()})
        for name in ("konlpy", "jpype", "_jpype"):
            loaded = sys.modules.get(name)
            origin = getattr(loaded, "__file__", None)
            if origin and not str(origin).isascii():
                raise RuntimeError(f"{name} was imported before the ASCII runtime was selected. "
                                   "Restart the kernel and call prepare_data before importing KoNLPy/JPype.")
        if str(python_cache) not in sys.path:
            sys.path.insert(0, str(python_cache))
        jvm = targets[-1]
        runtime["ascii_runtime"] = str(cache)
    from konlpy.tag import Okt
    return Okt(jvmpath=str(jvm), max_heap_size=1024)


def _valid_cached_tokens(tokens, n_lines):
    return (isinstance(tokens, list) and len(tokens) == n_lines and
            all(isinstance(line, list) and line and
                all(isinstance(token, str) and token for token in line) for line in tokens))


def _tokenize_documents(documents, runtime):
    cache_path = DATA / "okt_tokens.sqlite3"
    key = runtime["tokenizer_key"]
    connection = sqlite3.connect(cache_path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("""CREATE TABLE IF NOT EXISTS tokens (
        tokenizer_key TEXT NOT NULL, source_id TEXT NOT NULL, text_sha256 TEXT NOT NULL,
        line_tokens_json TEXT NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY (tokenizer_key, source_id, text_sha256))""")
    connection.execute("""CREATE TABLE IF NOT EXISTS tokenizer_metadata (
        tokenizer_key TEXT PRIMARY KEY, metadata_json TEXT NOT NULL)""")
    connection.execute("INSERT OR REPLACE INTO tokenizer_metadata VALUES (?, ?)",
                       (key, json.dumps(runtime, ensure_ascii=False, sort_keys=True)))
    connection.commit()
    document_tokens, line_tokens = [], []
    cached = generated = 0
    okt = None
    started = time.perf_counter()
    try:
        for position, record in enumerate(documents.to_dict("records"), 1):
            texts = record["text"].splitlines()
            text_hash = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
            row = connection.execute(
                "SELECT line_tokens_json FROM tokens WHERE tokenizer_key=? AND source_id=? AND text_sha256=?",
                (key, record["source_id"], text_hash)).fetchone()
            tokens = None
            if row is not None:
                try:
                    candidate = json.loads(row[0])
                    if _valid_cached_tokens(candidate, len(texts)):
                        tokens = candidate
                except (ValueError, TypeError):
                    pass
            if tokens is None:
                if okt is None:
                    okt = make_okt(runtime)
                tokens = [[word for word, _ in okt.pos(text, norm=False, stem=False)] for text in texts]
                if not _valid_cached_tokens(tokens, len(texts)):
                    raise ValueError(f"Okt produced an empty/invalid token sequence: {record['source_id']}")
                connection.execute("INSERT OR REPLACE INTO tokens VALUES (?, ?, ?, ?, ?)",
                                   (key, record["source_id"], text_hash,
                                    json.dumps(tokens, ensure_ascii=False, separators=(",", ":")), _now()))
                generated += 1
                if generated % 25 == 0:
                    connection.commit()
            else:
                cached += 1
            document_tokens.append([word for line in tokens for word in line])
            line_tokens.extend(tokens)
            if position % 1000 == 0:
                print(f"Okt full dataset {position}/{len(documents)} articles "
                      f"(cache={cached}, tokenized={generated})", flush=True)
        connection.commit()
        # Keep all runtime provenance, including an ASCII-copy path if needed.
        connection.execute("INSERT OR REPLACE INTO tokenizer_metadata VALUES (?, ?)",
                           (key, json.dumps(runtime, ensure_ascii=False, sort_keys=True)))
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        # Already completed articles remain resumable even after an exception.
        connection.commit()
        connection.close()
    return document_tokens, line_tokens, {
        "path": str(cache_path), "tokenizer_key": key, "articles_reused": cached,
        "articles_tokenized": generated, "elapsed_seconds": time.perf_counter() - started,
        "resume_policy": "Versioned per-article SQLite entries; commit every 25 newly tokenized articles and on exit",
    }


def prepare_data(zip_path=None):
    """Return the full input state expected by the Y1/Y2/Y3 experiment runner."""
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise RuntimeError("Start Python/kernel with PYTHONHASHSEED=20261119 before importing the experiment")
    random.seed(SEED)
    np.random.seed(SEED)
    for directory in (RESULTS, RESULTS / "scores", ROOT / "models"):
        directory.mkdir(parents=True, exist_ok=True)
    frames, report = load_dataset(zip_path)
    documents = frames["all"].copy()
    documents["label"] = (documents["variant_type"] != "human").astype(int)
    documents["split"] = documents["source_split"]
    documents["line_idx"] = -1
    line_records = []
    for record in documents.to_dict("records"):
        texts, labels, unchanged = _parse_row(record)
        ignored = set(unchanged)
        for index, (text, label) in enumerate(zip(texts, labels, strict=True)):
            line_records.append({"source_id": record["source_id"], "variant_type": record["variant_type"],
                                 "line_idx": index, "line_number": index + 1, "text": text,
                                 "label": label, "split": record["source_split"],
                                 "eligible": index not in ignored})
    lines = pd.DataFrame(line_records)
    runtime = tokenizer_runtime()
    document_tokens, line_tokens, cache_info = _tokenize_documents(documents, runtime)
    if len(document_tokens) != len(documents) or len(line_tokens) != len(lines):
        raise ValueError("Token arrays are not aligned with original documents/lines")
    manifest = DATA / "line_manifest.csv"
    stage = manifest.with_suffix(".csv.tmp")
    lines[["source_id", "variant_type", "line_idx", "line_number", "label", "split", "eligible"]].to_csv(
        stage, index=False, encoding="utf-8-sig", lineterminator="\n")
    stage.replace(manifest)
    run_config = {
        "seed": SEED, "versions": version_info(), "tokenization": TOKEN_SETTINGS,
        "tokenizer_runtime": runtime, "token_cache": cache_info,
        "n_documents": len(documents), "document_split_counts": documents["split"].value_counts().to_dict(),
        "n_lines_total": len(lines), "n_lines_eligible": int(lines["eligible"].sum()),
        "n_lines_excluded": int((~lines["eligible"]).sum()),
        "line_idx_base": 0, "unchanged_input_index_base": 0,
        "line_counts": [{"split": split, "total": int((lines["split"] == split).sum()),
                         "eligible": int(((lines["split"] == split) & lines["eligible"]).sum()),
                         "eligible_ai": int(((lines["split"] == split) & lines["eligible"] &
                                             (lines["label"] == 1)).sum())} for split in SPLITS],
        "token_counts": {"document": sum(map(len, document_tokens)), "line": sum(map(len, line_tokens))},
        "quality_filter_applied": False, "original_csvs_modified": False,
    }
    _write_json(RESULTS / "run_config.json", run_config)
    return {"documents": documents, "lines": lines, "document_tokens": document_tokens,
            "line_tokens": line_tokens, "dataset_report": report, "run_config": run_config}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Do not tokenize or fit any model")
    parser.add_argument("--zip", dest="zip_path", help="Path to the supplied original dataset archive")
    arguments = parser.parse_args()
    if arguments.validate_only:
        _, validated = load_dataset(arguments.zip_path)
        print(json.dumps({"documents": validated["n_documents"], "integrity": validated["integrity"],
                          "report": str(DATA / "dataset_report.json")}, ensure_ascii=False), flush=True)
    else:
        prepared = prepare_data(arguments.zip_path)
        print(RESULTS / "run_config.json", flush=True)
