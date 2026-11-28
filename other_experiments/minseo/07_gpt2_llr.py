"""Human LM vs AI LM log-likelihood ratio with KoGPT2 (Colab GPU). Context-free: one line at a time.

The neural version of the n-gram log ratio in 05:
1. Start from skt/kogpt2-base-v2 twice. Fine-tune one copy on TRAIN human lines ("human LM") and the other
   on TRAIN AI lines ("AI LM"; identical-to-original AI lines left out). Human lines are randomly
   subsampled to the number of AI lines so both models see the same amount of text.
2. Score every validation and test line, alone after the BOS token, with both models.
Per line we keep:
  llr_mean   mean over tokens of log P_AI(token) - log P_human(token)   (main feature)
  llr_std, llr_min, llr_max   spread of the per-token differences
  h_logppl, a_logppl          log perplexity under the human LM / AI LM
Output: $PLCM_OUT/gpt2_llr/features_{validation,test}.csv (one row per line, CSV order), report.json.
06 adds the "_diff" (difference from article mean) versions and fits the classifier on validation.
Usage: python 07_gpt2_llr.py
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast, get_linear_schedule_with_warmup

import common

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="skt/kogpt2-base-v2")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--maxlen", type=int, default=128)
ap.add_argument("--tokens", type=int, default=4000, help="max (batch size x sequence length) when scoring")
ap.add_argument("--seed", type=int, default=20261120)
args = ap.parse_args()

dev = "cuda"
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
tok = PreTrainedTokenizerFast.from_pretrained(args.model, bos_token="</s>", eos_token="</s>", unk_token="<unk>",
                                              pad_token="<pad>", mask_token="<mask>")
BOS, PAD = tok.bos_token_id, tok.pad_token_id


def encode(line):
    return [BOS] + (tok.encode(line)[: args.maxlen - 1] or [tok.unk_token_id])


def pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s); att[r, :len(s)] = 1
    return ids.to(dev), att.to(dev)


def finetune(lines, name):
    """Causal-LM fine-tuning of a fresh KoGPT2 copy on the given lines."""
    model = GPT2LMHeadModel.from_pretrained(args.model).to(dev)
    seqs = [encode(t) for t in lines]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = (len(seqs) + args.batch - 1) // args.batch * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time(); step = 0
    model.train()
    for ep in range(args.epochs):
        order = np.random.permutation(len(seqs))
        for b0 in range(0, len(order), args.batch):
            ids, att = pad([seqs[i] for i in order[b0:b0 + args.batch]])
            labels = ids.masked_fill(att == 0, -100)  # no loss on padding
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); step += 1
            if step % 500 == 0:
                print(f"{name} ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return model, round((time.time() - t0) / 60, 1)


@torch.no_grad()
def token_logprobs(model, seqs):
    """Per line: array of log-probs of its tokens (after BOS)."""
    out = [None] * len(seqs)
    order = list(np.argsort([len(s) for s in seqs]))
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(seqs[i]) > args.tokens:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    for idx in batches:
        ids, att = pad([seqs[i] for i in idx])
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=att).logits.float()[:, :-1]
        true_logit = logits.gather(-1, ids[:, 1:, None])[..., 0]
        lp = (true_logit - torch.logsumexp(logits, -1)).cpu().numpy()
        for r, i in enumerate(idx):
            out[i] = lp[r, : len(seqs[i]) - 1]
    return out


common.download()
arts = {s: common.load_articles(s) for s in common.SPLITS}
tr = common.line_table(arts["train"])
ai_lines = tr.loc[(tr["y"] == 1) & (tr["unchanged"] == 0), "text"].tolist()
human_all = tr.loc[tr["y"] == 0, "text"].tolist()
human_lines = random.sample(human_all, min(len(ai_lines), len(human_all)))
print(f"fine-tuning lines: human {len(human_lines)} (of {len(human_all)}), AI {len(ai_lines)}", flush=True)

lp = {s: {} for s in ("validation", "test")}
minutes = {}
for name, lines in (("human", human_lines), ("ai", ai_lines)):
    model, minutes[name] = finetune(lines, name)
    for s in lp:
        seqs = [encode(t) for a in arts[s] for t in a["lines"]]
        lp[s][name] = token_logprobs(model, seqs)
    del model; torch.cuda.empty_cache()

for s in lp:
    rows = []
    for h, a in zip(lp[s]["human"], lp[s]["ai"]):
        d = a - h
        rows.append((d.mean(), d.std(), d.min(), d.max(), -h.mean(), -a.mean()))
    f = pd.DataFrame(rows, columns=["llr_mean", "llr_std", "llr_min", "llr_max", "h_logppl", "a_logppl"])
    f.to_csv(common.out_path("gpt2_llr", f"features_{s}.csv"), index=False)
    y = common.line_table(arts[s])["y"].to_numpy()
    auc = common.f1_auc(y, f["llr_mean"].to_numpy(), 0.0)[1]
    print(f"{s}: llr_mean AUROC on its own {auc:.4f} (AI lines mean {f.llr_mean[y == 1].mean():.3f}, "
          f"human lines mean {f.llr_mean[y == 0].mean():.3f})", flush=True)
with open(common.out_path("gpt2_llr", "report.json"), "w") as fo:
    json.dump(dict(args=vars(args), train_minutes=minutes, human_lines=len(human_lines), ai_lines=len(ai_lines)),
              fo, indent=1)
