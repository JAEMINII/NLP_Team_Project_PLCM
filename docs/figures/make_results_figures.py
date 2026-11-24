"""Results-section slide figures (SVG, 1600x900). Numbers come from Experiments.md and the team branches.
Usage: python make_results_figures.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 900
BLUE, GRAY_BAR, INK, SEC, MUTED, GRID, RULE = "#2a78d6", "#b5b2a8", "#1f1f1e", "#52514e", "#898781", "#e1e0d9", "#1f1f1e"
F = 'font-family="Arial, Helvetica, sans-serif"'


def text(x, y, s, size=26, fill=INK, anchor="start", weight="normal", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {F} {extra}>{s}</text>'


def hbar(x, y, w, h, fill, r=5):
    r = min(r, w / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def save(name, body, w=W, h=H):
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']
    open(os.path.join(HERE, name + ".svg"), "w", encoding="utf-8").write("\n".join(head + body + ["</svg>"]))


# ---------------------------------------------------------------- slide 7: classical methods
# (label, member, AUROC, F1 or None, split, perplexity-based?)
DOC = [("Char n-gram + IG + NB", "Seongmin", 0.684, None, "val", False),
       ("Char n-gram BOW + NB", "Seongmin", 0.599, None, "val", False),
       ("Bigram perplexity", "Seyong", 0.535, None, "val", True),
       ("Embeddings + k-NN", "Seyong", 0.506, None, "val", True)]
LINE = [("Char n-gram + IG + NB", "Seongmin", 0.736, 0.555, "val", False),
        ("Char n-gram TF-IDF + LR", "Jaemin", 0.730, 0.559, "test", False),
        ("Stylistic features + LR", "Minseo", 0.722, 0.551, "test", False),
        ("Morpheme n-gram + LR", "Seyong", 0.709, 0.543, "test", False),
        ("n-gram LM log-ratio", "Minseo", 0.654, 0.506, "test", True),
        ("KoGPT2 perplexity", "Minseo", 0.587, 0.481, "test", True),
        ("Bigram perplexity", "Seyong", 0.458, 0.479, "test", True)]


def classical_bars():
    lo, hi = 0.4, 0.8
    b = []

    def panel(x0, title, rows, color):
        lab_w, bar_w, top = 300, 360, 150
        xa = x0 + lab_w
        X = lambda v: xa + (v - lo) / (hi - lo) * bar_w
        step, h = 78, 44
        bottom = top + 7 * step
        b.append(text(xa + bar_w / 2, top - 52, title, 32, INK, "middle", "bold"))
        for t in (0.4, 0.5, 0.6, 0.7, 0.8):
            b.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 16}" y2="{bottom - 20}" stroke="{GRID}" stroke-width="1.5"/>')
            b.append(text(X(t), bottom + 12, f"{t:.1f}", 22, MUTED, "middle"))
        b.append(f'<line x1="{X(0.5):.1f}" x2="{X(0.5):.1f}" y1="{top - 16}" y2="{bottom - 20}" stroke="{SEC}" stroke-width="2" stroke-dasharray="7 6"/>')
        b.append(text(X(0.5), top - 22, "random", 20, SEC, "middle"))
        b.append(text(xa + bar_w / 2, bottom + 48, "AUROC", 24, SEC, "middle"))
        for i, (lab, _, auc, _, split, ppl) in enumerate(rows):
            y = top + i * step
            mark = "†" if split == "val" else ""
            b.append(text(xa - 16, y + h / 2 + 9, lab + mark, 23, INK, "end"))
            w = X(auc) - xa
            b.append(hbar(xa, y, w, h, GRAY_BAR if ppl else color))
            vx = max(xa + w, X(0.5)) + 10  # keep the value clear of the dashed "random" line
            b.append(text(vx, y + h / 2 + 9, f"{auc:.3f}", 23, INK, "start", "bold"))

    panel(30, "Document-level", DOC, BLUE)
    panel(810, "Line-level", LINE, BLUE)
    b.append(f'<line x1="800" x2="800" y1="90" y2="760" stroke="{GRID}" stroke-width="2"/>')
    # legend
    lx, ly = 60, 850
    for c, t in ((BLUE, "n-gram / feature-based"), (GRAY_BAR, "perplexity / similarity-based")):
        b.append(f'<rect x="{lx}" y="{ly - 20}" width="24" height="24" rx="4" fill="{c}"/>')
        b.append(text(lx + 34, ly, t, 22, SEC))
        lx += 34 + len(t) * 11.5 + 40
    b.append(text(1570, ly, "† validation; others test", 20, MUTED, "end"))
    save("classical_bars", b)


def classical_table():
    cols = [("Level", 60, "start"), ("Method", 230, "start"), ("Member", 760, "start"), ("AUROC", 1080, "end"),
            ("AI-line F1", 1290, "end"), ("Split", 1480, "end")]
    b, y, rh = [], 120, 52
    b.append(f'<line x1="50" x2="1550" y1="{y - 50}" y2="{y - 50}" stroke="{RULE}" stroke-width="3"/>')
    for name, x, anc in cols:
        b.append(text(x, y - 14, name, 26, INK, anc, "bold"))
    b.append(f'<line x1="50" x2="1550" y1="{y + 6}" y2="{y + 6}" stroke="{RULE}" stroke-width="1.5"/>')
    y += rh
    best = {"Document": max(r[2] for r in DOC), "Line": max(r[2] for r in LINE)}
    for level, rows in (("Document", DOC), ("Line", LINE)):
        for i, (lab, mem, auc, f1, split, ppl) in enumerate(rows):
            fill = SEC if ppl else INK
            if i == 0:
                b.append(text(60, y, level, 26, INK, "start", "bold"))
            b.append(text(230, y, lab, 26, fill))
            b.append(text(760, y, mem, 26, SEC))
            b.append(text(1080, y, f"{auc:.3f}", 26, BLUE if auc == best[level] else fill, "end", "bold" if auc == best[level] else "normal"))
            b.append(text(1290, y, "—" if f1 is None else f"{f1:.3f}", 26, fill, "end"))
            b.append(text(1480, y, split, 26, SEC, "end"))
            y += rh
        if level == "Document":
            b.append(f'<line x1="50" x2="1550" y1="{y - rh + 20}" y2="{y - rh + 20}" stroke="{GRID}" stroke-width="1.5"/>')
            y += 6
    b.append(f'<line x1="50" x2="1550" y1="{y - rh + 20}" y2="{y - rh + 20}" stroke="{RULE}" stroke-width="3"/>')
    b.append(text(60, y + 14, "Gray rows: perplexity / similarity-based. Document-level F1 is not comparable (different label), so it is omitted.", 20, MUTED))
    b.append(text(60, y + 44, "AI-line F1 ≈ 0.48 when every line is predicted as AI (31.6% AI lines).", 20, MUTED))
    save("classical_table", b)


for f in (classical_bars, classical_table):
    f()
print("ok")
