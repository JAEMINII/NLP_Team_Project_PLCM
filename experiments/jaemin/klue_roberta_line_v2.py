"""KLUE-RoBERTa line classifier, run 1 of the improvement plan (Colab GPU).

Same model and input as the first run (target line + "[prev] [SEP] [next]"), plus:
- saves validation AND test line scores (needed for post-processing chosen on validation),
- saves the model and a per-epoch checkpoint to Google Drive, and resumes from the last finished epoch,
- seed is a CLI argument (the first run used 20261119).
Protocol.md round 2 options:
- --context_side prev: context is only the preceding lines (GPT-Killer-style input: target + earlier text),
- --train_csv: train on another CSV (D1 = train + layout-augmented articles) instead of plcm_v8_train.csv,
- --layout_dir: also score the T2 sets (plcm_v8_layout_{validation,test}.csv) -> {val,test}_layout_scores.npy,
- --eval_only: load <out>/model and only write the T2 scores (re-evaluating an already trained run).
Usage (Colab):  !python klue_roberta_line_v2.py --seed 20261120 --out /content/drive/MyDrive/PLCM_runs/klue_line_ctx1
"""
import argparse, csv, json, os, random, subprocess, time
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261120)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="klue/roberta-base")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--maxlen", type=int, default=192)
ap.add_argument("--context", type=int, default=1, help="lines of context on each side (0 = target line only)")
ap.add_argument("--context_side", choices=["both", "prev"], default="both")
ap.add_argument("--train_csv", default=None)
ap.add_argument("--layout_dir", default=None)
ap.add_argument("--eval_only", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
IDS = {"train": "161S2yEVWt9pDvX6v9fTbLBjhg_lyVXMl", "validation": "1RdhPHjXfBz6Vf9p1ibpWKcIPYLEnOcCa",
       "test": "1wmnC8NCQ30Zl_RzawHql6dOVlXnW8k-3"}
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
csv.field_size_limit(10**9)
os.makedirs("data", exist_ok=True)
for s, i in IDS.items():
    p = f"data/plcm_v8_{s}.csv"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sL", f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t", "-o", p], check=True)


def load(path):
    arts = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        arts.append(dict(lines=r["text"].split("\n"), labels=json.loads(r["line_labels"]),
                         unchanged=set(json.loads(r["unchanged_ai_line_indices"]))))
    return arts


def examples(arts, drop_unchanged):
    ex, c = [], args.context
    for a in arts:
        L = a["lines"]
        for k, (l, y) in enumerate(zip(L, a["labels"])):
            if drop_unchanged and k in a["unchanged"]:
                continue
            prev = " ".join(L[max(0, k - c):k])
            ctx = (prev if args.context_side == "prev" else prev + " [SEP] " + " ".join(L[k + 1:k + 1 + c])) if c else ""
            ex.append((l, ctx, y))
    return ex


data = {s: load(f"data/plcm_v8_{s}.csv") for s in IDS}
if args.train_csv:
    data["train"] = load(args.train_csv)
if args.layout_dir:
    for s in ("validation", "test"):
        data[f"{s}_layout"] = load(os.path.join(args.layout_dir, f"plcm_v8_layout_{s}.csv"))
print({s: len(a) for s, a in data.items()}, vars(args), flush=True)
saved = os.path.join(args.out, "model")
tok = AutoTokenizer.from_pretrained(saved if args.eval_only else args.model)
dev = "cuda"
model = AutoModelForSequenceClassification.from_pretrained(saved if args.eval_only else args.model, num_labels=2).to(dev)


def collate(b):
    if args.context:
        enc = tok([x[0] for x in b], [x[1] for x in b], truncation="longest_first", max_length=args.maxlen,
                  padding=True, return_tensors="pt", return_token_type_ids=False)
    else:
        enc = tok([x[0] for x in b], truncation=True, max_length=args.maxlen, padding=True, return_tensors="pt",
                  return_token_type_ids=False)
    enc["labels"] = torch.tensor([x[2] for x in b]); return enc


train = examples(data["train"], True)
g = torch.Generator(); g.manual_seed(args.seed)
dl = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=2, generator=g)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = len(dl) * args.epochs
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda")
ckpt = os.path.join(args.out, "checkpoint.pt")
start_ep = args.epochs if args.eval_only else 0
if not args.eval_only and os.path.exists(ckpt):
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
    scaler.load_state_dict(st["scaler"]); start_ep = st["epoch"] + 1
    print(f"resumed after epoch {st['epoch']}", flush=True)
print(f"train lines {len(train)}, steps {steps}", flush=True)
t0 = time.time(); step = start_ep * len(dl)
for ep in range(start_ep, args.epochs):
    model.train()
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); step += 1
        if step % 200 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                "scaler": scaler.state_dict(), "epoch": ep}, ckpt)
    print(f"saved checkpoint after epoch {ep}", flush=True)
if not args.eval_only:
    model.save_pretrained(saved); tok.save_pretrained(saved)


@torch.no_grad()
def predict(arts):
    model.eval(); out = []
    for b in DataLoader(examples(arts, False), batch_size=128, collate_fn=collate):
        b = {k: v.to(dev) for k, v in b.items()}; b.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def f1_auc(y, s, th):
    p = s >= th; tp = (y * p).sum(); f1 = 2 * tp / (y.sum() + p.sum())
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum()
    return round(float(f1), 4), round(float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))), 4)


if args.layout_dir:
    np.save(os.path.join(args.out, "val_layout_scores.npy"), predict(data["validation_layout"]))
    np.save(os.path.join(args.out, "test_layout_scores.npy"), predict(data["test_layout"]))
    print("saved T2 layout scores", flush=True)
if args.eval_only:
    raise SystemExit(0)
yv = np.array([y for a in data["validation"] for y in a["labels"]], float); sv = predict(data["validation"])
yt = np.array([y for a in data["test"] for y in a["labels"]], float); st_ = predict(data["test"])
np.save(os.path.join(args.out, "val_scores.npy"), sv); np.save(os.path.join(args.out, "test_scores.npy"), st_)
th = max(np.quantile(sv, np.linspace(0.01, 0.99, 197)), key=lambda t: f1_auc(yv, sv, t)[0])
rep = {"args": vars(args), "threshold_from_validation": float(th), "validation_f1_auc": f1_auc(yv, sv, th),
       "test_f1_auc": f1_auc(yt, st_, th), "train_minutes": round((time.time() - t0) / 60, 1)}
json.dump(rep, open(os.path.join(args.out, "report.json"), "w"), indent=1)
print("REPORT_JSON " + json.dumps(rep), flush=True)
