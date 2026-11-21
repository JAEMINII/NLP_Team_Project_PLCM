"""Verify the public subset, without requiring private news data or training."""
import ast
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "y1_y2_y3_v1"


def main():
    publication = json.loads((ROOT / "publication_manifest.json").read_text(encoding="utf-8"))
    expected = publication["published_original_files"]
    for item in expected:
        path = ROOT / item["path"]
        assert path.resolve().is_relative_to(ROOT.resolve())
        raw = path.read_bytes()
        assert len(raw) == item["bytes"], item["path"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"], item["path"]
    forbidden = ("text", "line_text", "clean_body", "source_text", "original_span_text", "source_title")
    csv_files = []
    for path in ROOT.rglob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
        assert not set(header) & set(forbidden), f"Article content column found: {path}"
        assert path.stat().st_size < 2_000_000, f"Bulk CSV found: {path}"
        assert not path.is_relative_to(ROOT / "data"), path
        csv_files.append(path)
    assert not list(ROOT.rglob("*.npz"))
    assert not list(ROOT.rglob("*.sqlite*"))
    assert not list(ROOT.rglob("*.zip"))
    for path in (ROOT / "src").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"))
    notebook = json.loads(next(ROOT.glob("*.ipynb")).read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(cells) == 7 and all(cell["execution_count"] is not None for cell in cells)
    assert not any(output.get("output_type") == "error" for cell in cells for output in cell.get("outputs", []))
    historical = json.loads((ROOT / "results" / "verification_report.json").read_text(encoding="utf-8"))
    assert historical["passed"] and historical["metric_rows_recomputed"] == 60
    with (ROOT / "results" / "y1_line_error_cases.csv").open(encoding="utf-8-sig", newline="") as handle:
        errors = list(csv.DictReader(handle))
    assert len(errors) == 5 and all(row["true_label"] != row["pred"] for row in errors)
    print(json.dumps({"passed": True, "published_original_files_verified": len(expected),
                      "small_csv_files_checked": len(csv_files), "executed_code_cells": len(cells),
                      "historical_metric_rows": 60, "raw_article_csvs_included": False}))


if __name__ == "__main__":
    main()
