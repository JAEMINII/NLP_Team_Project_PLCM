"""Collect final-protocol runs into one result table (CPU only, no model, no data CSVs).

Reads every run folder <model>_<input>_<data>_s<seed>/ under --runs that has metrics.json (made by
eval_protocol.py) and report.json (made by 08_final_protocol.py). Smoke-test folders (_smoke) are skipped.
Runs with the same model, input and data are grouped; with several seeds the table shows mean +- std,
with one seed just the value.

Outputs in --out (default results/3차):
  all_results.md    tables: main metrics, T1 per type and boundary metrics, T2 per layout, run info
  all_results.json  per-run values and per-group summaries
  runs/<run>/       with --copy: metrics.json, report.json and the 4 score files of each run
                    (model weights, checkpoints and logs are not copied)

Usage: python 09_collect_results.py --runs "<folder with run folders>" [--copy]
"""
import argparse
import json
import os
import re
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True, help="folder that holds the run folders")
ap.add_argument("--out", default=os.path.join(HERE, "results", "3차"))
ap.add_argument("--copy", action="store_true", help="copy json and score files into <out>/runs/")
args = ap.parse_args()

NAME = re.compile(r"^(?P<model>.+)_(?P<input>line|article)_(?P<data>D0|D1)_s(?P<seed>\d+)$")
LAYOUTS = ("contig3", "scatter3", "single1", "contig5")
KINDS = ("front", "middle", "end", "full")
COPY_FILES = ("metrics.json", "report.json", "val_scores.npy", "test_scores.npy",
              "val_layout_scores.npy", "test_layout_scores.npy")
MODEL_LABEL = {"koelectra-small": "KoELECTRA-small", "kanana-2-1.3b": "Kanana-2 1.3B"}
INPUT_LABEL = {"line": "줄 하나만", "article": "기사 전체"}


def read_run(path, m):
    """Flat dict of the values used in the tables for one run folder."""
    met = json.load(open(os.path.join(path, "metrics.json"), encoding="utf-8"))
    rep = json.load(open(os.path.join(path, "report.json"), encoding="utf-8"))
    t, o, d = met["T1_test"], met["T1_test"]["overall"], met["T1_test"]["diagnostics"]
    r = dict(run=os.path.basename(path), model=m["model"], input=m["input"], data=m["data"], seed=int(m["seed"]),
             threshold=met["threshold"], val_f1=met["T1_validation"]["f1"],
             f1=o["f1"], precision=o["precision"], recall=o["recall"], auroc=o["auroc"],
             human_fp=t["human_fp_rate"], adj_fp=d["adj_human_fp_rate"], far_fp=d["far_human_fp_rate"],
             edge_recall=d["ai_edge_recall"], inner_recall=d["ai_inner_recall"])
    for k in KINDS:
        r[f"f1_{k}"] = t["by_kind"][k]["f1"]
    for split, key in (("T2_test", "t2"), ("T2_validation", "t2val")):
        x = met.get(split, {})
        for lay in LAYOUTS:
            if lay in x:
                r[f"{key}_{lay}_f1"], r[f"{key}_{lay}_auroc"] = x[lay]["f1"], x[lay]["auroc"]
        r[f"{key}_drop"] = x.get("contig3_minus_scatter3_f1")
    r.update(params_m=rep["model_params_million"], trainable_m=rep["trainable_params_million"],
             lora=bool(rep.get("lora")), max_input_tokens=rep["max_input_tokens"], epochs=rep["args"]["epochs"],
             lr=rep["args"]["lr"], batch=rep["args"]["batch"], train_minutes=rep["train_minutes"],
             predict_minutes=rep["predict_minutes"], gpu=rep["gpu"], nonfinite_skipped=rep["nonfinite_skipped"])
    return r


runs = []
for name in sorted(os.listdir(args.runs)):
    m = NAME.match(name)
    p = os.path.join(args.runs, name)
    if m and os.path.exists(os.path.join(p, "metrics.json")) and os.path.exists(os.path.join(p, "report.json")):
        runs.append(read_run(p, m.groupdict()))
if not runs:
    raise SystemExit(f"no finished run folders under {args.runs}")

# group seeds: model order as listed above, then input (line, article), then data (D0, D1)
order = lambda r: (list(MODEL_LABEL).index(r["model"]) if r["model"] in MODEL_LABEL else 99, r["model"],
                   ["line", "article"].index(r["input"]), r["data"])
groups = {}
for r in sorted(runs, key=order):
    groups.setdefault((r["model"], r["input"], r["data"]), []).append(r)
NUM_KEYS = [k for k, v in runs[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k not in ("seed",)]


def summary(rs):
    s = dict(model=rs[0]["model"], input=rs[0]["input"], data=rs[0]["data"], seeds=[r["seed"] for r in rs])
    for k in NUM_KEYS:
        v = [r[k] for r in rs if r.get(k) is not None]
        if v:
            s[k] = round(float(np.mean(v)), 4)
            s[k + "_std"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None
    return s


summ = [summary(rs) for rs in groups.values()]


def val(s, k, pct=False):
    """'0.662' or '0.662 ± 0.004' (rates as percent)."""
    if s.get(k) is None:
        return "-"
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.3f}".replace("-0.000", "0.000"))
    return f(s[k]) + (f" ± {f(s[k + '_std'])}" if s.get(k + "_std") is not None else "")


label = lambda s: f"{MODEL_LABEL.get(s['model'], s['model'])} | {INPUT_LABEL[s['input']]} | {s['data']}"
seeds = lambda s: ", ".join(str(x) for x in s["seeds"])
lines = ["# 최종 프로토콜 실험 결과표 (민서)", "",
         "`09_collect_results.py`가 실행 폴더의 `metrics.json`, `report.json`으로 만든 표다. 기준값은 T1 validation에서 "
         "정하고 T1 test와 T2에 그대로 썼다. 시드가 여러 개면 평균 ± 표준편차, 하나면 그 값이다.", "",
         "## 1. 주요 지표 (T1 test, T2 test)", "",
         "| 모델 | 입력 | 데이터 | 시드 | T1 val F1 | T1 test F1 | 정밀도 | 재현율 | AUROC | T2 contig3 F1 | T2 scatter3 F1 | contig3 - scatter3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for s in summ:
    lines.append(f"| {label(s)} | {seeds(s)} | {val(s, 'val_f1')} | {val(s, 'f1')} | {val(s, 'precision')} | "
                 f"{val(s, 'recall')} | {val(s, 'auroc')} | {val(s, 't2_contig3_f1')} | {val(s, 't2_scatter3_f1')} | "
                 f"{val(s, 't2_drop')} |")
lines += ["", "## 2. T1 test 유형별 F1과 경계 지표", "",
          "옆 줄 오탐률 = 부분 재작성 기사에서 AI 구간 바로 옆 사람 줄을 AI로 판정한 비율, 먼 줄 오탐률 = 같은 기사의 나머지 "
          "사람 줄. 가장자리 재현율 = 사람 줄과 맞닿은 AI 줄을 찾은 비율, 안쪽 재현율 = 양옆이 모두 AI인 줄.", "",
          "| 모델 | 입력 | 데이터 | front | middle | end | full | human 기사 오탐률 | 옆 줄 오탐률 | 먼 줄 오탐률 | 가장자리 재현율 | 안쪽 재현율 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for s in summ:
    lines.append(f"| {label(s)} | " + " | ".join(val(s, f"f1_{k}") for k in KINDS) + " | "
                 + " | ".join(val(s, k, pct=True) for k in ("human_fp", "adj_fp", "far_fp", "edge_recall", "inner_recall"))
                 + " |")
lines += ["", "## 3. T2 배치별 F1 / AUROC (test)", "",
          "single1은 기사당 AI 줄이 1개라 AI 비율이 낮아 F1이 낮게 나온다. 줄을 구분하는 능력은 AUROC로 본다.", "",
          "| 모델 | 입력 | 데이터 | contig3 | scatter3 | single1 | contig5 | 하락폭 (test) | 하락폭 (validation) |",
          "|---|---|---|---|---|---|---|---|---|"]
for s in summ:
    cells = [f"{val(s, f't2_{lay}_f1')} / {val(s, f't2_{lay}_auroc')}" for lay in LAYOUTS]
    lines.append(f"| {label(s)} | " + " | ".join(cells) + f" | {val(s, 't2_drop')} | {val(s, 't2val_drop')} |")
lines += ["", "## 4. 실행 정보", "",
          "| 실행 | 파라미터(M) | 학습 파라미터(M) | 최대 입력 토큰 | epoch | lr | 배치 | 학습(분) | 예측(분) | GPU | 건너뛴 배치 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(runs, key=order):
    lines.append(f"| `{r['run']}` | {r['params_m']:.1f} | {r['trainable_m']:.2f}{' (LoRA)' if r['lora'] else ''} | "
                 f"{r['max_input_tokens']} | {r['epochs']} | {r['lr']:g} | {r['batch']} | {r['train_minutes']} | "
                 f"{r['predict_minutes']} | {r['gpu']} | {r['nonfinite_skipped']} |")

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "all_results.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(args.out, "all_results.json"), "w", encoding="utf-8") as f:
    json.dump(dict(groups=summ, runs=sorted(runs, key=order)), f, indent=1, ensure_ascii=False)
if args.copy:
    for r in runs:
        dst = os.path.join(args.out, "runs", r["run"])
        os.makedirs(dst, exist_ok=True)
        for fn in COPY_FILES:
            src = os.path.join(args.runs, r["run"], fn)
            if os.path.exists(src):
                shutil.copy2(src, dst)
print(f"{len(runs)} runs in {len(summ)} groups -> {os.path.join(args.out, 'all_results.md')}")
print("\n".join(lines[6:8 + len(summ)]))
