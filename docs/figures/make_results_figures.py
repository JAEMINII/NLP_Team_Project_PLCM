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
# (label lines for the chart, method, member, AUROC val, AUROC test, F1 val, F1 test, note)
DOC = [(["Char n-gram", "+ IG + NB"], "Char n-gram + IG + NB", "Seongmin", 0.684, 0.708, None, None),
       (["Morpheme n-gram", "+ LR"], "Morpheme n-gram + LR", "Seyong", 0.647, 0.647, None, None),
       (["Char n-gram", "BOW + NB"], "Char n-gram BOW + NB", "Seongmin", 0.599, 0.601, None, None),
       (["Word unigram", "+ NB"], "Word unigram + NB", "Seyong", 0.549, 0.537, None, None),
       (["Embeddings", "+ k-NN"], "Embeddings (fastText) + k-NN", "Seyong", 0.528, 0.512, None, None),
       (["Bigram", "perplexity"], "Bigram perplexity", "Seyong", 0.478, 0.432, None, None)]
LINE = [(["Char n-gram", "TF-IDF + LR"], "Char n-gram TF-IDF + LR", "Jaemin", 0.723, 0.730, 0.556, 0.559),
        (["Stylistic", "features + LR"], "Stylistic features + LR", "Minseo", 0.680, 0.722, 0.527, 0.551),
        (["Char n-gram", "+ IG + NB"], "Char n-gram + IG + NB", "Seongmin", 0.716, 0.713, 0.553, 0.551),
        (["Morpheme", "n-gram + LR"], "Morpheme n-gram + LR", "Seyong", 0.706, 0.709, 0.544, 0.543),
        (["n-gram LM", "log-ratio"], "n-gram LM log-ratio", "Minseo", 0.663, 0.654, 0.514, 0.506),
        (["KoGPT2", "perplexity"], "KoGPT2 perplexity", "Minseo", 0.548, 0.587, 0.480, 0.481),
        (["Bigram", "perplexity"], "Bigram perplexity", "Seyong", 0.463, 0.458, 0.478, 0.479)]
VAL_C, TEST_C = "#9ec3ef", BLUE


def classical_table():
    cols = [("Level", 50, "start"), ("Method", 220, "start"), ("Member", 760, "start"),
            ("AUROC val", 1060, "end"), ("AUROC test", 1235, "end"), ("F1 val", 1385, "end"), ("F1 test", 1550, "end")]
    rh, y = 50, 100
    b = [f'<line x1="40" x2="1560" y1="{y - 48}" y2="{y - 48}" stroke="{RULE}" stroke-width="3"/>']
    for name, x, anc in cols:
        b.append(text(x, y - 12, name, 25, INK, anc, "bold"))
    b.append(f'<line x1="40" x2="1560" y1="{y + 6}" y2="{y + 6}" stroke="{RULE}" stroke-width="1.5"/>')
    y += rh
    fmt = lambda v: "—" if v is None else f"{v:.3f}"
    for level, rows in (("Document", DOC), ("Line", LINE)):
        best = max(r[4] if r[4] is not None else -1 for r in rows)
        for i, (_, meth, mem, av, at, fv, ft) in enumerate(rows):
            if i == 0:
                b.append(text(50, y, level, 25, INK, "start", "bold"))
            b.append(text(220, y, meth, 25, INK))
            b.append(text(760, y, mem, 25, SEC))
            b.append(text(1060, y, fmt(av), 25, SEC, "end"))
            b.append(text(1235, y, fmt(at), 25, BLUE if at == best else INK, "end", "bold" if at == best else "normal"))
            b.append(text(1385, y, fmt(fv), 25, SEC, "end"))
            b.append(text(1550, y, fmt(ft), 25, INK, "end"))
            y += rh
        if level == "Document":
            b.append(f'<line x1="40" x2="1560" y1="{y - rh + 18}" y2="{y - rh + 18}" stroke="{GRID}" stroke-width="1.5"/>')
            y += 8
    b.append(f'<line x1="40" x2="1560" y1="{y - rh + 18}" y2="{y - rh + 18}" stroke="{RULE}" stroke-width="3"/>')
    save("classical_table", b, h=y + 10)


def classical_chart(name, title, rows):
    """Wide grouped bar chart: validation (light) and test (dark) AUROC per method."""
    Wc, Hc = 1600, 405
    L, R, T, B, lo, hi = 110, 1570, 70, 330, 0.4, 0.8
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = [text(L, 40, title, 30, INK, "start", "bold")]
    lx = R - 330
    for c, t in ((VAL_C, "validation"), (TEST_C, "test")):
        b.append(f'<rect x="{lx}" y="20" width="22" height="22" rx="4" fill="{c}"/>'); b.append(text(lx + 30, 39, t, 22, SEC)); lx += 170
    for t in (0.4, 0.5, 0.6, 0.7, 0.8):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 14, Y(t) + 8, f"{t:.1f}", 21, MUTED, "end"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}" stroke="{SEC}" stroke-width="2" stroke-dasharray="7 6"/>')
    b.append(text(R, Y(0.5) - 8, "random", 19, SEC, "end"))
    b.append(text(40, (T + B) / 2, "AUROC", 22, SEC, "middle", extra=f'transform="rotate(-90 40 {(T + B) / 2:.1f})"'))
    gw = (R - L) / len(rows); bw = min(70, gw * 0.3)
    for i, (lines, _, _, av, at, _, _) in enumerate(rows):
        cx = L + gw * (i + 0.5)
        for v, c, dx in ((av, VAL_C, -bw - 3), (at, TEST_C, 3)):
            x = cx + dx
            if v is None:
                b.append(text(x + bw / 2, B - 10, "n/a", 18, MUTED, "middle"))
                continue
            top = Y(max(v, lo))
            b.append(f'<path d="M{x:.1f},{B} V{top + 4:.1f} Q{x:.1f},{top:.1f} {x + 4:.1f},{top:.1f} H{x + bw - 4:.1f} Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + 4:.1f} V{B} Z" fill="{c}"/>')
            b.append(text(x + bw / 2, top - 8, f"{v:.3f}", 19, INK, "middle", "bold" if c == TEST_C else "normal"))
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 34 + j * 26, ln, 21, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save(name, b, w=Wc, h=Hc)


def classical_bars():
    classical_chart("classical_doc_bars", "Document-level", DOC)
    classical_chart("classical_line_bars", "Line-level", LINE)


# ---------------------------------------------------------------- slide 8: encoders and context range
# (label lines, test AI-line F1 raw, test F1 after HMM; None = not run). KLUE-RoBERTa runs, klue_roberta_analysis.md 6.4
CTX = [(["Best classical", "(TF-IDF + LR)"], 0.559, None),
       (["Line only", "(ctx0)"], 0.683, 0.832),
       (["± 1 line", "(ctx1)"], 0.797, 0.833),
       (["± 2 lines", "(ctx2)"], 0.822, 0.833),
       (["Whole", "article"], 0.863, 0.864)]
HMM_FILL = "#e6f0fb"


def context_bars():
    Wc, Hc = 1600, 525
    L, R, T, B, lo, hi = 110, 1570, 80, 440, 0.5, 0.9
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    lx = R - 430
    b.append(f'<rect x="{lx}" y="22" width="22" height="22" rx="4" fill="{BLUE}"/>'); b.append(text(lx + 30, 41, "model", 22, SEC))
    lx += 140
    b.append(f'<rect x="{lx + 1}" y="23" width="20" height="20" rx="4" fill="{HMM_FILL}" stroke="{BLUE}" stroke-width="2"/>')
    b.append(text(lx + 30, 41, "+ HMM smoothing", 22, SEC))
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 14, Y(t) + 8, f"{t:.1f}", 21, MUTED, "end"))
    b.append(text(40, (T + B) / 2, "AI-line F1 (test)", 22, SEC, "middle", extra=f'transform="rotate(-90 40 {(T + B) / 2:.1f})"'))
    gw = (R - L) / len(CTX); bw = 92
    for i, (lines, raw, hm) in enumerate(CTX):
        cx = L + gw * (i + 0.5)
        bars = [(raw, GRAY_BAR if i == 0 else BLUE, None, -bw / 2 if hm is None else -bw - 4)]
        if hm is not None:
            bars.append((hm, HMM_FILL, BLUE, 4))
        for v, fill, stroke, dx in bars:
            x, top = cx + dx, Y(v)
            st = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
            b.append(f'<path d="M{x:.1f},{B} V{top + 5:.1f} Q{x:.1f},{top:.1f} {x + 5:.1f},{top:.1f} H{x + bw - 5:.1f} '
                     f'Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + 5:.1f} V{B} Z" fill="{fill}"{st}/>')
            b.append(text(x + bw / 2, top - 10, f"{v:.3f}", 22, INK if stroke is None else BLUE, "middle", "bold"))
        for j, ln in enumerate(lines):
            b.append(text(cx, B + 38 + j * 28, ln, 23, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    save("context_hmm_bars", b, w=Wc, h=Hc)


for f in (classical_bars, classical_table, context_bars):
    f()
print("ok")
