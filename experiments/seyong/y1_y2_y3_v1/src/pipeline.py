"""Resumable stages: persist completed outputs, settings and artifact hashes."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np

from common import ROOT, RESULTS, file_hash, write_json


def _fingerprint(state, stage):
    dependencies = {
        "Y1": ["common.py", "perplexity.py", "y1.py"],
        "Y2": ["common.py", "y2.py"],
        "Y3": ["common.py", "y3.py"],
        "OOF": ["common.py", "perplexity.py", "y2.py", "oof.py"],
    }[stage]
    value = {"stage": stage, "data": file_hash(ROOT / "data" / "plcm_v8_all.csv"),
             "protocol": file_hash(ROOT / "protocol.json"),
             "tokenization": {
                 "versions": state["run_config"]["versions"],
                 "settings": state["run_config"]["tokenization"],
                 "key": state["run_config"]["tokenizer_runtime"]["tokenizer_key"],
             },
             "code": {name: file_hash(ROOT / "src" / name) for name in dependencies}}
    if stage in ("Y3", "OOF"):
        y2_summary = json.loads((RESULTS / "y2_summary.json").read_text(encoding="utf-8"))
        winner = y2_summary["best_representation"]
        chosen = next(row for row in y2_summary["comparison"] if row["representation"] == winner)
        value["y2_selection"] = {"representation": winner, "k": chosen["k"]}
        if stage == "Y3":
            value["y2_vectors"] = file_hash(RESULTS / f"vectors_{winner}.npz")
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def progress(stage, status, details=None):
    path = RESULTS / "progress.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["current_stage"] = stage
    payload["stages"][stage] = {"status": status, "details": details}
    write_json(path, payload)


def _outputs(stage):
    patterns = {
        "Y1": ["y1_*", "scores/y1_*"],
        "Y2": ["y2_*", "vectors_*.npz", "scores/y2_*"],
        "Y3": ["y3_*"],
        "OOF": ["oof_*", "oof_folds/**/*", "scores/*_oof_*"],
    }[stage]
    return sorted({p for pattern in patterns for p in RESULTS.glob(pattern) if p.is_file()})


def stage(state, name, function):
    fingerprint = _fingerprint(state, name)
    checkpoint = RESULTS / "checkpoints" / f"{name}.json"
    summary = RESULTS / ("oof_summary.json" if name == "OOF" else f"{name.lower()}_summary.json")
    if checkpoint.exists() and summary.exists():
        item = json.loads(checkpoint.read_text(encoding="utf-8"))
        valid = item.get("fingerprint") == fingerprint
        valid = valid and all((RESULTS / path).exists() and file_hash(RESULTS / path) == digest
                              for path, digest in item.get("artifacts", {}).items())
        if valid:
            print(f"[{name}] resumed verified completed outputs", flush=True)
            progress(name, "complete", "resumed verified saved outputs")
            return json.loads(summary.read_text(encoding="utf-8"))
    print(f"[{name}] started", flush=True)
    progress(name, "running")
    try:
        result = function()
        write_json(summary, result)
        outputs = _outputs(name)
        if not outputs:
            raise ValueError(f"{name} produced no artifacts")
        write_json(checkpoint, {"fingerprint": fingerprint,
                   "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "artifacts": {p.relative_to(RESULTS).as_posix(): file_hash(p) for p in outputs}})
        progress(name, "complete", {"saved_files": len(outputs)})
        print(f"[{name}] complete and saved ({len(outputs)} files)", flush=True)
        return result
    except BaseException as error:
        progress(name, "interrupted", {"error": str(error), "traceback": traceback.format_exc()})
        raise


def stage_y1(state):
    from y1 import run_y1
    return stage(state, "Y1", lambda: run_y1(state))


def stage_y2(state):
    from y2 import run_y2
    result = stage(state, "Y2", lambda: run_y2(state))
    if "representations" not in state:
        state["representations"] = {}
        expected = state["documents"]["source_id"].to_numpy(dtype=str)
        for name in ("fasttext_mean", "doc2vec_dbow", "tfidf_lsa"):
            with np.load(RESULTS / f"vectors_{name}.npz", allow_pickle=False) as arrays:
                assert np.array_equal(arrays["source_ids"], expected)
                state["representations"][name] = arrays["vectors"].copy()
    return result


def stage_y3(state, y2):
    from y3 import run_y3
    return stage(state, "Y3", lambda: run_y3(state, y2))


def stage_oof(state, y2):
    from oof import run_oof
    return stage(state, "OOF", lambda: run_oof(state, y2))
