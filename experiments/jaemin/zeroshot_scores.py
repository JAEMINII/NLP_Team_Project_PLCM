"""Zero-shot line scores from causal LMs (experiment H): no training, only the decision threshold is chosen on validation.

For every line, from the token log-probabilities of an observer LM (and a performer LM for Binoculars):
  ppl   score = - mean token NLL of the line under the observer (AI text tends to have lower perplexity)
  bino  score = - (mean NLL) / (mean cross-entropy of performer next-token distribution vs observer log-probs)
        (Binoculars, Hans et al. 2024; observer and performer must share the tokenizer)
Two inputs:
  line  the line alone (after a start token)
  ctx   the line after the preceding lines of the same article (one causal pass per window; long articles get
        windows that move by about half a window, a line's score is the mean over the windows it appears in)
Higher score = more AI-like. Scores are written in CSV line order for T1 (validation, test) and T2 (layout sets) into
sibling run folders <parent of --out>/zeroshot_<name>_<ppl|bino>_<line|ctx>/; --out itself gets report.json as the
"finished" marker for the notebook queue.
Usage: python zeroshot_scores.py --name qwen2.5-1.5b --observer Qwen/Qwen2.5-1.5B --performer Qwen/Qwen2.5-1.5B-Instruct \
           --layout_dir data --out PLCM_runs/zeroshot_qwen2.5-1.5b
"""
import argparse, csv, json, os, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--observer", required=True)
ap.add_argument("--performer", default=None, help="enables Binoculars (same tokenizer as the observer)")
ap.add_argument("--layout_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--maxlen", type=int, default=1024)
ap.add_argument("--line_max", type=int, default=128)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()
csv.field_size_limit(10**9)
dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.observer)
START = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
NL = tok("\n", add_special_tokens=False)["input_ids"]
load_lm = lambda m: AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float16).to(dev).eval()
obs = load_lm(args.observer)
perf = load_lm(args.performer) if args.performer else None
SETS = {"val": "data/plcm_v8_validation.csv", "test": "data/plcm_v8_test.csv",
        "val_layout": os.path.join(args.layout_dir, "plcm_v8_layout_validation.csv"),
        "test_layout": os.path.join(args.layout_dir, "plcm_v8_layout_test.csv")}


@torch.no_grad()
def token_stats(ids, mask):
    """Per position t >= 1: NLL of token t and Binoculars cross-entropy, from the logits at t-1. B x (T-1) each."""
    lo = obs(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    logp = torch.log_softmax(lo, -1); del lo
    nll = -logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    if perf is None:
        return nll, None
    pp = torch.softmax(perf(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
    return nll, -(pp * logp).sum(-1)


def line_mode(lines):
    """Each line alone after the start token. Returns per-line (sum NLL, sum cross-entropy, token count)."""
    enc = [[START] + t[:args.line_max] for t in tok(lines, add_special_tokens=False)["input_ids"]]
    out = np.zeros((len(enc), 3))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))   # similar lengths per batch
    for i in range(0, len(order), args.batch):
        idx = order[i:i + args.batch]; T = max(len(enc[j]) for j in idx)
        ids = torch.full((len(idx), T), PAD); mask = torch.zeros(len(idx), T, dtype=torch.long)
        for b, j in enumerate(idx):
            ids[b, :len(enc[j])] = torch.tensor(enc[j]); mask[b, :len(enc[j])] = 1
        nll, x = token_stats(ids.to(dev), mask.to(dev))
        m = mask[:, 1:].to(dev).float()
        out[idx, 0] = (nll * m).sum(1).cpu().numpy()
        out[idx, 1] = ((x if x is not None else nll) * m).sum(1).cpu().numpy()
        out[idx, 2] = m.sum(1).cpu().numpy()
    return out


def ctx_mode(lines):
    """Lines in article order; a line is scored given the earlier lines of its window."""
    L = [t[:args.line_max] for t in tok(lines, add_special_tokens=False)["input_ids"]]
    acc, cnt, start = np.zeros((len(L), 3)), np.zeros(len(L)), 0
    while True:
        ids, spans, k = [START], [], start
        while k < len(L) and len(ids) + len(L[k]) + len(NL) <= args.maxlen:
            spans.append((k, len(ids), len(ids) + len(L[k]))); ids += L[k] + NL; k += 1
        if not spans:   # a single line longer than the window cannot happen with line_max < maxlen
            raise RuntimeError("window too small")
        nll, x = token_stats(torch.tensor([ids], device=dev), torch.ones(1, len(ids), dtype=torch.long, device=dev))
        nll = nll[0].cpu().numpy(); x = x[0].cpu().numpy() if x is not None else nll
        for j, s, e in spans:   # tokens s..e-1 are predicted at positions s-1..e-2
            acc[j] += [nll[s - 1:e - 1].sum(), x[s - 1:e - 1].sum(), e - s]; cnt[j] += 1
        if k >= len(L):
            break
        start = max(start + 1, start + len(spans) // 2)
    return acc / cnt[:, None]


NONFINITE = {"lines": 0}


def scores(stats):
    bad = ~np.isfinite(stats).all(1); NONFINITE["lines"] += int(bad.sum())   # fp16 overflow check
    stats = np.where(np.isfinite(stats), stats, 0.0)
    n = np.maximum(stats[:, 2], 1)
    s = {"ppl": -stats[:, 0] / n}
    if perf is not None:
        s["bino"] = -(stats[:, 0] / n) / np.maximum(stats[:, 1] / n, 1e-6)
    return s


t0 = time.time(); parent = os.path.dirname(os.path.normpath(args.out)); written = []
for key, path in SETS.items():
    arts = [r["text"].split("\n") for r in csv.DictReader(open(path, encoding="utf-8-sig", newline=""))]
    flat = [l for a in arts for l in a]
    res = {"line": scores(line_mode(flat)),
           "ctx": scores(np.concatenate([ctx_mode(a) for a in arts]))}
    for inp, d in res.items():
        for kind, s in d.items():
            run = os.path.join(parent, f"zeroshot_{args.name}_{kind}_{inp}"); os.makedirs(run, exist_ok=True)
            np.save(os.path.join(run, f"{key}_scores.npy"), s.astype(np.float32)); written.append(run)
    print(f"{key}: {len(arts)} articles, {len(flat)} lines, {time.time() - t0:.0f}s", flush=True)
rep = {"args": vars(args), "runs": sorted(set(written)), "minutes": round((time.time() - t0) / 60, 1),
       "nonfinite_line_stats": NONFINITE["lines"],
       "note": "zero-shot: no training; threshold chosen on T1 validation by evaluate_run.py"}
for run in set(written):
    json.dump(rep, open(os.path.join(run, "report.json"), "w"), indent=1)
os.makedirs(args.out, exist_ok=True); json.dump(rep, open(os.path.join(args.out, "report.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
