"""KoELECTRA-small line classifier (Colab GPU).

Input per line: target line, plus "[prev] [SEP] [next]" as the second sentence when --context 1
(the same input format as experiments/jaemin, so results are directly comparable).
--context 0 feeds the target line only.

Training drops AI lines that are character-identical to the original (unchanged_ai_line_indices);
evaluation uses every line. The threshold is chosen on validation and test is scored once.
With --context 1 the trained model is also scored on test with each article's lines shuffled
(the "shuffled context" test): neighbours are then random lines of the same article.

2nd-round options (defaults reproduce the 1st round):
  --ctx_dropout P  in training only, with probability P a line's context is replaced: half of those times
                   by empty neighbours, the other half by two random lines of the same article.
                   The model can then not rely on its neighbours alone. Evaluation context is unchanged.
  --adj_weight W   in training only, the loss of a human line right next to an AI line is multiplied by W
                   (a direct penalty on the neighbour false positives).
3rd-round option:
  --shuffle_ctx 1  "within-article shuffled context" for training AND evaluation. The two context lines are
                   not the real neighbours but other lines of the same article: in training two different
                   random lines are drawn again every time a line is seen; validation and test use one fixed
                   random line order per article (common.shuffle_perms). The real line order, and so the
                   "AI lines come in a run" structure, can then not be learned; comparing a line with the
                   rest of its article still can. The model is also scored on test in the REAL order
                   (test_original_scores.npy) to see how it behaves on real documents.

Outputs in $PLCM_OUT/<run>/, run = electra_ctx{0,1}_lr{lr}[_drop{P}][_adj{W}]:
val_scores.npy, test_scores.npy, test_shuffled_scores.npy (context 1 only), report.json.
(1st-round folders were named electra_ctx1 / electra_ctx0; 06 reads both kinds.)
Usage: python 01_koelectra.py --context 1 --lr 3e-5 [--ctx_dropout 0.5] [--adj_weight 2] [--shuffle_ctx 1]
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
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
ap.add_argument("--ctx_dropout", type=float, default=0.0)
ap.add_argument("--adj_weight", type=float, default=1.0)
ap.add_argument("--shuffle_ctx", type=int, default=0, choices=[0, 1])
args = ap.parse_args()
if not args.context and (args.ctx_dropout or args.adj_weight != 1 or args.shuffle_ctx):
    raise SystemExit("--ctx_dropout / --adj_weight / --shuffle_ctx are meant for --context 1 only")

run = f"electra_ctx{args.context}_lr{args.lr:.0e}"
run += f"_drop{args.ctx_dropout:g}" if args.ctx_dropout else ""
run += f"_adj{args.adj_weight:g}" if args.adj_weight != 1 else ""
run += "_shufctx" if args.shuffle_ctx else ""
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
common.download()
data = {s: common.load_articles(s) for s in common.SPLITS}
dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)


def examples(arts, drop_unchanged, perms=None):
    """(line, prev, next, label, loss weight, doc, position) per line in CSV order.

    With perms, prev/next come from the shuffled line order. The loss weight is args.adj_weight for a
    human line next to an AI line, 1 otherwise (it only matters in training).
    """
    ex = []
    for d, a in enumerate(arts):
        lines, labels = a["lines"], a["labels"]
        order = perms[d] if perms is not None else np.arange(len(lines))
        where = np.empty(len(order), int); where[order] = np.arange(len(order))  # position of line k in order
        for k, y in enumerate(labels):
            if drop_unchanged and k in a["unchanged"]:
                continue
            i = where[k]
            prev = lines[order[i - 1]] if i > 0 else ""
            nxt = lines[order[i + 1]] if i + 1 < len(order) else ""
            next_to_ai = y == 0 and any(labels[j] == 1 for j in (k - 1, k + 1) if 0 <= j < len(labels))
            ex.append((lines[k], prev, nxt, y, args.adj_weight if next_to_ai else 1.0, d, k))
    return ex


def make_collate(train_mode):
    def collate(b):
        firsts, ctxs = [], []
        for line, prev, nxt, _, _, d, k in b:
            if train_mode and args.shuffle_ctx:  # two different random other lines of the same article
                others = [j for j in range(len(data["train"][d]["lines"])) if j != k]
                pick = random.sample(others, min(2, len(others)))
                prev = data["train"][d]["lines"][pick[0]] if pick else ""
                nxt = data["train"][d]["lines"][pick[1]] if len(pick) > 1 else ""
            if train_mode and args.ctx_dropout and random.random() < args.ctx_dropout:
                if random.random() < 0.5:
                    prev, nxt = "", ""
                else:
                    pool = data["train"][d]["lines"]
                    prev, nxt = random.choice(pool), random.choice(pool)
            firsts.append(line); ctxs.append(prev + " [SEP] " + nxt)
        if args.context:
            enc = tok(firsts, ctxs, truncation="longest_first", max_length=args.maxlen,
                      padding=True, return_tensors="pt")
        else:
            enc = tok(firsts, truncation=True, max_length=args.maxlen, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([x[3] for x in b])
        enc["weights"] = torch.tensor([x[4] for x in b], dtype=torch.float)
        return enc
    return collate


# ---------------------------------------------------------------- train
train = examples(data["train"], drop_unchanged=True)
g = torch.Generator(); g.manual_seed(args.seed)
dl = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=make_collate(True), num_workers=2,
                generator=g)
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
        y, w = b.pop("labels"), b.pop("weights")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**b).logits
        loss = (F.cross_entropy(logits.float(), y, reduction="none") * w).sum() / w.sum()  # weighted mean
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
    for b in DataLoader(ex, batch_size=256, collate_fn=make_collate(False)):
        b = {k: v.to(dev) for k, v in b.items()}; b.pop("labels"); b.pop("weights")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


df_val = common.line_table(data["validation"]); df_test = common.line_table(data["test"])
if args.shuffle_ctx:
    sv = predict(examples(data["validation"], False, common.shuffle_perms(data["validation"])))
    st = predict(examples(data["test"], False, common.shuffle_perms(data["test"])))
else:
    sv = predict(examples(data["validation"], False))
    st = predict(examples(data["test"], False))
np.save(common.out_path(run, "val_scores.npy"), sv)
np.save(common.out_path(run, "test_scores.npy"), st)
th = common.pick_threshold(df_val["y"].to_numpy(), sv)
rep = dict(args=vars(args), run=run, train_minutes=train_min,
           validation=common.metrics(df_val, sv, th)["overall"], test=common.metrics(df_test, st, th))
if args.shuffle_ctx:  # the shuffle-trained model on real documents (real line order)
    so = predict(examples(data["test"], False))
    np.save(common.out_path(run, "test_original_scores.npy"), so)
    rep["test_original"] = common.metrics(df_test, so, th)
elif args.context:
    perms = common.shuffle_perms(data["test"])
    ss = predict(examples(data["test"], False, perms))
    np.save(common.out_path(run, "test_shuffled_scores.npy"), ss)
    rep["test_shuffled"] = common.metrics(df_test, ss, th)
with open(common.out_path(run, "report.json"), "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
print("REPORT", run, "| validation", rep["validation"], "| test", rep["test"]["overall"], flush=True)
if "test_shuffled" in rep:
    print("REPORT", run, "| test shuffled", rep["test_shuffled"]["overall"], flush=True)
if "test_original" in rep:
    print("REPORT", run, "| test real order", rep["test_original"]["overall"], flush=True)
