"""Package verified full-dataset results; never run analysis or change its files.

The ZIP uses project-relative paths at its root.  MANIFEST.json records every
included source file's byte count/SHA-256, full dataset counts and audit identity.
Only a completely written and rechecked temporary ZIP replaces the destination.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / "세용_Y1_Y2_Y3_전체10000기사_결과.zip"
NOTEBOOK = "세용_Y1_Y2_Y3_전체10000기사.ipynb"
ROOT_FILES = ("README.md", "최종_분석결과_세용.md", "RESUME.md", "protocol.json",
              "requirements.txt", "run_full.ps1", NOTEBOOK)
DATA_FILES = ("plcm_v8_all.csv", "plcm_v8_train.csv", "plcm_v8_validation.csv",
              "plcm_v8_test.csv", "dataset_report.json", "line_manifest.csv")
SPLIT_COUNTS = {"train": 7000, "validation": 1500, "test": 1500}
MAIN_VECTORS = {f"results/vectors_{name}.npz" for name in
                ("fasttext_mean", "doc2vec_dbow", "tfidf_lsa")}
VERIFICATION = "results/verification_report.json"
BLOCK = 1024 * 1024


class PackagingError(ValueError):
    """A complete, current result bundle cannot be established."""


def require(condition, message):
    if not condition:
        raise PackagingError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        value = json.load(handle)
    require(isinstance(value, dict), f"A JSON object is required: {path}")
    return value


def _source(relative):
    """Resolve a project path, rejecting linked or escaped inputs."""
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts,
            f"Unsafe project-relative path: {relative}")
    path = ROOT / relative
    require(path.resolve().is_relative_to(ROOT.resolve()), f"Input escapes project root: {relative}")
    require(path.is_file() and not path.is_symlink(), f"Missing or linked input file: {relative}")
    return path


def validate_verification():
    """Reject partial audits, stale notebooks, or changed audited artifacts."""
    path = _source(VERIFICATION)
    report = _read_json(path)
    require(report.get("passed") is True, "verification_report.json must have passed=true")
    require(report.get("require_notebook") is True and report.get("require_oof") is True,
            "A full notebook + OOF verification is required; partial audits cannot be packaged")
    notebook = report.get("notebook")
    require(isinstance(notebook, dict) and notebook.get("path") == NOTEBOOK,
            "Verification must identify the final full-dataset notebook")
    digest = notebook.get("sha256")
    require(_valid_hash(digest) and sha256_file(_source(NOTEBOOK)) == digest,
            "Notebook changed after verification; run verify_outputs.py again")
    require(isinstance(notebook.get("executed_code_cells"), int)
            and notebook["executed_code_cells"] >= 6 and notebook.get("error_outputs") == 0,
            "Verified notebook must contain executed experiment cells without errors")
    file_hashes = report.get("file_sha256")
    require(isinstance(file_hashes, dict) and file_hashes,
            "Verification is missing its audited file hashes")
    require(file_hashes.get(NOTEBOOK) == digest,
            "Verification notebook hash differs from its audited file hash")
    for relative, expected in file_hashes.items():
        require(_valid_hash(expected), f"Invalid verification hash: {relative}")
        require(sha256_file(_source(relative)) == expected,
                f"Audited file changed after verification: {relative}")
    # Check the artifact itself, rather than relying only on report assertions.
    notebook_json = _read_json(_source(NOTEBOOK))
    cells = [cell for cell in notebook_json.get("cells", []) if cell.get("cell_type") == "code"]
    require(len(cells) == notebook["executed_code_cells"], "Executed notebook cell count differs from verification")
    require(all(cell.get("execution_count") is not None for cell in cells), "Notebook contains unexecuted cells")
    require(all(output.get("output_type") != "error" for cell in cells for output in cell.get("outputs", [])),
            "Notebook contains an error output")
    return report


def _allowed_result(relative):
    parts = relative.parts
    lowered = tuple(part.lower() for part in parts)
    if "__pycache__" in lowered or any(part.startswith(".") for part in parts):
        return False
    name = relative.name.lower()
    if name.endswith((".tmp", ".pyc", ".pyo", ".model", ".joblib", ".pkl", ".pickle")) or ".sqlite" in name:
        return False
    # Keep small stage-hash JSONs required by verify_outputs.py.  Fold-level
    # representation caches live one level deeper and are reproducible inputs.
    if len(parts) >= 3 and lowered[:2] == ("results", "checkpoints"):
        return len(parts) == 3 and relative.suffix.lower() == ".json"
    if relative.suffix.lower() == ".npz":
        return relative.as_posix() in MAIN_VECTORS
    return True


def collect_files():
    files = {_source(name) for name in ROOT_FILES}
    files.update(_source(Path("data") / name) for name in DATA_FILES)
    for path in (ROOT / "src").glob("*.py"):
        if path.name != "pilot_sampling_reference.py":
            files.add(_source(path.relative_to(ROOT)))
    require(any(path.name == "verify_outputs.py" for path in files), "Missing verification source code")
    for path in (ROOT / "results").rglob("*"):
        if path.is_file() and _allowed_result(path.relative_to(ROOT)):
            files.add(_source(path.relative_to(ROOT)))
    for relative in MAIN_VECTORS | {VERIFICATION, "results/summary.json", "results/oof_summary.json"}:
        path = _source(relative)
        require(path in files, f"Required result was not selected: {relative}")
    # User-selected reference code is optional and stays in its own directory.
    reference = ROOT / "reference"
    if reference.is_dir():
        for path in reference.rglob("*"):
            relative = path.relative_to(ROOT)
            if (path.is_file() and "__pycache__" not in relative.parts
                    and not any(part.startswith(".") for part in relative.parts)
                    and path.suffix.lower() not in (".pyc", ".pyo", ".tmp")):
                files.add(_source(relative))
    java_provenance = ROOT / "runtime" / "java_download.json"
    if java_provenance.is_file():
        files.add(_source(java_provenance.relative_to(ROOT)))
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def validate_dataset(records):
    """Record the actual full corpus, requiring original CSV byte identities."""
    by_path = {item["path"]: item for item in records}
    report = _read_json(_source("data/dataset_report.json"))
    require(report.get("n_documents") == 10000, "Dataset report must describe all 10000 articles")
    require(report.get("quality_filter_applied") is False, "Dataset report unexpectedly applies a quality filter")
    require(all(report.get("integrity", {}).get(key) is True for key in
                ("disjoint_source_ids", "union_equals_all", "all_cell_values_match", "all_line_metadata_valid")),
            "Original dataset integrity checks must all pass")
    header = None
    csvs, ids, observed_splits = {}, {}, {}
    csv.field_size_limit(100_000_000)
    for name in ("all", "train", "validation", "test"):
        relative = f"data/plcm_v8_{name}.csv"
        path = _source(relative)
        count = 0
        source_ids = set()
        split_counts = Counter()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            require(columns and len(columns) == 23 and len(set(columns)) == 23,
                    f"Expected the 23 original columns: {relative}")
            if header is None:
                header = columns
            require(columns == header, f"Original CSV schemas differ: {relative}")
            require("source_id" in columns and "source_split" in columns, f"Missing identity columns: {relative}")
            for row in reader:
                sid = row.get("source_id")
                require(sid and sid not in source_ids, f"Empty or duplicate source_id in {relative}")
                require(None not in row and all(value is not None for value in row.values()),
                        f"Malformed CSV row in {relative}")
                source_ids.add(sid)
                split_counts[row["source_split"]] += 1
                count += 1
        expected_rows = 10000 if name == "all" else SPLIT_COUNTS[name]
        expected_splits = SPLIT_COUNTS if name == "all" else {name: expected_rows}
        require(count == expected_rows and dict(split_counts) == expected_splits,
                f"Incorrect original article/split counts in {relative}")
        require(report.get("splits", {}).get(name, {}).get("rows") == count,
                f"Dataset report row count differs: {relative}")
        original = report.get("input", {}).get("csvs", {}).get(name, {})
        require(_valid_hash(original.get("sha256"))
                and original["sha256"] == by_path[relative]["sha256"]
                and original.get("bytes") == by_path[relative]["bytes"],
                f"CSV differs from the original archive hash/bytes: {relative}")
        csvs[name] = {"path": relative, "rows": count, "bytes": by_path[relative]["bytes"],
                      "sha256": by_path[relative]["sha256"], "original_archive_member": original.get("archive_member")}
        ids[name], observed_splits[name] = source_ids, dict(split_counts)
    require(not (ids["train"] & ids["validation"] or ids["train"] & ids["test"]
                 or ids["validation"] & ids["test"]), "Original split IDs overlap")
    require(ids["all"] == ids["train"] | ids["validation"] | ids["test"],
            "Included original split IDs do not cover all.csv")
    return {"original_article_count": 10000, "included_article_count": 10000,
            "sampling_applied": False, "fraction": 1.0, "original_split_sizes": SPLIT_COUNTS,
            "observed_split_counts": observed_splits, "column_count": len(header), "columns": header,
            "csvs": csvs, "original_archive": report.get("input", {}).get("archive"),
            "quality_filter_applied": False,
            "line_counts": {key: value for key, value in report["splits"]["all"].items()
                            if key.startswith("n_lines_")},
            "disjoint_split_ids": True, "split_union_equals_all": True}


def _verify_zip(path, records, manifest):
    with zipfile.ZipFile(path, "r") as archive:
        expected = {record["path"] for record in records} | {"MANIFEST.json"}
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == expected, "ZIP member list differs from manifest")
        require(archive.testzip() is None, "ZIP CRC integrity check failed")
        require(json.loads(archive.read("MANIFEST.json").decode("utf-8")) == manifest,
                "ZIP manifest content differs from the prepared manifest")
        for record in records:
            info = archive.getinfo(record["path"])
            require(info.file_size == record["bytes"], f"ZIP member byte count differs: {record['path']}")
            digest = hashlib.sha256()
            with archive.open(record["path"], "r") as handle:
                for block in iter(lambda: handle.read(BLOCK), b""):
                    digest.update(block)
            require(digest.hexdigest() == record["sha256"], f"ZIP member hash differs: {record['path']}")
    # A source edited during packaging must not silently produce a stale bundle.
    for record in records:
        source = _source(record["path"])
        require(source.stat().st_size == record["bytes"] and sha256_file(source) == record["sha256"],
                f"Source file changed during packaging: {record['path']}")


def package_results():
    """Build the final ZIP after successful verification; return small metadata."""
    report = validate_verification()
    files = collect_files()
    records = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                "sha256": sha256_file(path)} for path in files]
    full_dataset = validate_dataset(records)
    protocol = _read_json(_source("protocol.json"))
    verification_record = next(record for record in records if record["path"] == VERIFICATION)
    manifest = {"schema_version": 1, "project": "plcm_v8_full",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive_layout": "project-relative paths at ZIP root", "seed": protocol.get("seed"),
        "protocol_id": protocol.get("protocol_id"), "full_dataset": full_dataset,
        "verification": {"path": VERIFICATION, "sha256": verification_record["sha256"],
                         "passed": True, "require_notebook": True, "require_oof": True,
                         "notebook": report["notebook"]},
        "inclusion_policy": {
            "source_code": "src/*.py except pilot_sampling_reference.py",
            "data": "Original four CSVs, dataset_report.json, line_manifest.csv",
            "results": "All reports/scores/OOF fold scores+metadata and three main representation NPZs",
            "optional": "User-selected reference/ files; runtime/java_download.json provenance only",
            "excluded": ["models/", ".venv/", "work/", "__pycache__/", "SQLite token cache",
                         "Java binaries", "results/checkpoints/ nested fold representation caches",
                         "NPZs other than the three main representation files", "temporary files"],
            "small_checkpoint_metadata": "Main vector hashes, direct stage JSONs, and OOF fold metadata retained for independent verification"},
        "source_file_count": len(records), "archive_member_count": len(records) + 1, "files": records}
    stage = DEST.with_suffix(DEST.suffix + ".tmp")
    require(stage.resolve().parent == DEST.resolve().parent, "Temporary ZIP must remain beside destination")
    try:
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as archive:
            for record in records:
                archive.write(_source(record["path"]), arcname=record["path"])
            archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        _verify_zip(stage, records, manifest)
        validate_verification()
        stage.replace(DEST)
    except Exception:
        stage.unlink(missing_ok=True)
        raise
    return {"path": str(DEST.resolve()), "files": len(records) + 1,
            "bytes": DEST.stat().st_size, "sha256": sha256_file(DEST)}


def main():
    try:
        result = package_results()
    except (PackagingError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"Packaging failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
