"""Greedy ensemble selection on T1 validation (no test scores are looked at).

Starting from the run with the best validation F1, repeatedly add the run (with replacement) whose addition to the
mean log-odds gives the highest validation F1; stop when no run improves it. The chosen members are written as a
run folder with ensemble_runs.py-style scores; score it afterwards with evaluate_run.py (adds HMM and test).
Usage: python ensemble_select.py RUNS_DIR DATA_DIR OUT_NAME RUN [RUN ...]
"""
import csv, json, os, sys
import numpy as np

csv.field_size_limit(10**9)
runs_dir, data, name, cands = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
y = np.concatenate([json.loads(r["line_labels"]) for r in
                    csv.DictReader(open(os.path.join(data, "plcm_v8_validation.csv"), encoding="utf-8-sig", newline=""))]).astype(float)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
S = {c: logit(np.load(os.path.join(runs_dir, c, "val_scores.npy"))) for c in cands}


def best_f1(s):
    best = 0.0
    for t in np.quantile(s, np.linspace(0.01, 0.99, 197)):
        p = s >= t; best = max(best, 2 * (y * p).sum() / (y.sum() + p.sum()))
    return float(best)


chosen = [max(cands, key=lambda c: best_f1(S[c]))]; score = best_f1(S[chosen[0]]); log = [(list(chosen), score)]
while True:
    trial = {c: best_f1(np.mean([S[m] for m in chosen + [c]], 0)) for c in cands}
    c = max(trial, key=trial.get)
    if trial[c] <= score + 1e-4:
        break
    chosen.append(c); score = trial[c]; log.append((list(chosen), score))
for members, f in log:
    print(f"val F1 {f:.4f}  " + " + ".join(members))
out = os.path.join(runs_dir, name); os.makedirs(out, exist_ok=True)
for f in ("val_scores.npy", "test_scores.npy", "val_layout_scores.npy", "test_layout_scores.npy"):
    if all(os.path.exists(os.path.join(runs_dir, m, f)) for m in chosen):
        np.save(os.path.join(out, f), np.mean([logit(np.load(os.path.join(runs_dir, m, f))) for m in chosen], 0))
open(os.path.join(out, "members.txt"), "w").write("\n".join(chosen) + "\n")
json.dump({"selection": "greedy on T1 validation F1, with replacement", "steps": log}, open(os.path.join(out, "selection.json"), "w"), indent=1)
