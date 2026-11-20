"""KoELECTRA-small line classifier (Colab GPU).

Input per line: target line, plus "[prev] [SEP] [next]" as the second sentence when --context 1
(the same input format as experiments/jaemin, so results are directly comparable).
--context 0 feeds the target line only.

Training drops AI lines that are character-identical to the original (unchanged_ai_line_indices);
evaluation uses every line. The threshold is chosen on validation and test is scored once.
With --context 1 the trained model is also scored on test with each article's lines shuffled
(the "shuffled context" test): neighbours are then random lines of the same article.

Outputs in $PLCM_OUT/electra_ctx{0,1}/: val_scores.npy, test_scores.npy,
test_shuffled_scores.npy (context 1 only), report.json.
Usage: python 01_koelectra.py --context 1
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import common

ap = argparse.ArgumentParser()
ap.add_argument("--context", type=int, default=1, choices=[0, 1])
ap.add_argument("--model", default="monologg/koelectra-small-v3-discriminator")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)  # small ELECTRA usually needs a higher lr than base models
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--maxlen", type=int, default=192)
ap.add_argument("--seed", type=int, default=20261120)
args = ap.parse_args()

run = f"electra_ctx{args.context}"
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
common.download()
data = {s: common.load_articles(s) for s in common.SPLITS}
dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)


def examples(arts, drop_unchanged, perms=None):
    """(line, context, label) per line in CSV order. With perms, context comes from the shuffled order."""
    ex = []
    for d, a in enumerate(arts):
        lines, labels = a["lines"], a["labels"]
        order = perms[d] if perms is not None else np.arange(len(lines))
        where = np.empty(len(order), int); where[order] = np.arange(len(order))  # position of line k in order
        for k, y in enumerate(labels):
            if drop_unchanged and k in a["unchanged"]:
                continue
            ctx = None
            if args.context:
                i = where[k]
                prev = lines[order[i - 1]] if i > 0 else ""
                nxt = lines[order[i + 1]] if i + 1 < len(order) else ""
                ctx = prev + " [SEP] " + nxt
            ex.append((lines[k], ctx, y))
    return ex


def collate(b):
    if args.context:
        enc = tok([x[0] for x in b], [x[1] for x in b], truncation="longest_first", max_length=args.maxlen,
                  padding=True, return_tensors="pt")
    else:
        enc = tok([x[0] for x in b], truncation=True, max_length=args.maxlen, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([x[2] for x in b])
    return enc


# ---------------------------------------------------------------- train
train = examples(data["train"], drop_unchanged=True)
g = torch.Generator(); g.manual_seed(args.seed)
dl = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=2, generator=g)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = len(dl) * args.epochs
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda")
print(f"{run}: train lines {len(train)}, steps {steps}", flush=True)
t0 = time.time(); step = 0
for ep in range(args.epochs):
    model.train()
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step(); step += 1
        if step % 500 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
train_min = round((time.time() - t0) / 60, 1)


# ---------------------------------------------------------------- predict
@torch.no_grad()
def predict(ex):
    model.eval(); out = []
    for b in DataLoader(ex, batch_size=256, collate_fn=collate):
        b = {k: v.to(dev) for k, v in b.items()}; b.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


df_val = common.line_table(data["validation"]); df_test = common.line_table(data["test"])
sv = predict(examples(data["validation"], False))
st = predict(examples(data["test"], False))
np.save(common.out_path(run, "val_scores.npy"), sv)
np.save(common.out_path(run, "test_scores.npy"), st)
th = common.pick_threshold(df_val["y"].to_numpy(), sv)
rep = dict(args=vars(args), train_minutes=train_min,
           validation=common.metrics(df_val, sv, th)["overall"], test=common.metrics(df_test, st, th))
if args.context:
    perms = common.shuffle_perms(data["test"])
    ss = predict(examples(data["test"], False, perms))
    np.save(common.out_path(run, "test_shuffled_scores.npy"), ss)
    rep["test_shuffled"] = common.metrics(df_test, ss, th)
with open(common.out_path(run, "report.json"), "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
print("REPORT", json.dumps({k: rep[k] for k in ("validation",)}, ensure_ascii=False),
      "test", rep["test"]["overall"], flush=True)
