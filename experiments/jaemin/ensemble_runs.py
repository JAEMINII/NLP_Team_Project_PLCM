"""Average the line scores of several runs (mean log-odds, no weights) into a new run folder.

Usage: python ensemble_runs.py RUNS_DIR OUT_NAME RUN [RUN ...]
Then score it like any run: python evaluate_run.py RUNS_DIR/OUT_NAME DATA_DIR
"""
import os, sys
import numpy as np

runs_dir, name, members = sys.argv[1], sys.argv[2], sys.argv[3:]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
out = os.path.join(runs_dir, name)
os.makedirs(out, exist_ok=True)
for f in ("val_scores.npy", "test_scores.npy", "val_layout_scores.npy", "test_layout_scores.npy"):
    np.save(os.path.join(out, f), np.mean([logit(np.load(os.path.join(runs_dir, m, f))) for m in members], 0))
with open(os.path.join(out, "members.txt"), "w") as fh:
    fh.write("\n".join(members) + "\n")
print(name, "=", " + ".join(members))
