"""Draw the Dataset-section slide figures as SVG (1600x900). Numbers come from Dataset.md and Experiments.md.
Usage: python make_dataset_figures.py   (writes the SVGs next to this file)
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 900
BLUE, GRAY, LIGHT, EDGE = "#2a78d6", "#9a978e", "#f2f1ed", "#c9c7bf"
INK, SEC, MUTED, GRID = "#1f1f1e", "#52514e", "#898781", "#e1e0d9"
F = 'font-family="Arial, Helvetica, sans-serif"'


def svg(body):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                      f'<rect width="{W}" height="{H}" fill="#ffffff"/>'] + body + ["</svg>"])


def text(x, y, s, size=26, fill=INK, anchor="start", weight="normal", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {F} {extra}>{s}</text>'


def hbar(x, y, w, h, fill, r=5):
    """Horizontal bar anchored on the left, rounded on the right end only."""
    r = min(r, w / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def vbar(x, base, top, w, fill, r=5):
    """Vertical bar anchored on the baseline, rounded on the top end only."""
    r = min(r, (base - top) / 2)
    return (f'<path d="M{x:.1f},{base:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{base:.1f} Z" fill="{fill}"/>')


def save(name, body):
    open(os.path.join(HERE, name + ".svg"), "w", encoding="utf-8").write(svg(body))


# ---------------------------------------------------------------- Fig: task (article -> per-line labels)
def task():
    b, n, lh, g, y0 = [], 8, 56, 18, 190
    ai = {3, 4, 5}
    lens = [0.92, 0.78, 0.86, 0.95, 0.70, 0.88, 0.81, 0.60]

    def line(x, w, k, colored):
        y = y0 + k * (lh + g)
        fill, stroke, ink = (BLUE, BLUE, "#ffffff") if colored else (LIGHT, EDGE, "#bdbbb3")
        out = [f'<rect x="{x}" y="{y}" width="{w}" height="{lh}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>']
        out.append(f'<rect x="{x + 22}" y="{y + lh / 2 - 5}" width="{(w - 44) * lens[k]:.1f}" height="10" rx="5" fill="{ink}" opacity="0.85"/>')
        return out

    for k in range(n):
        b += line(110, 440, k, False)
        b += line(1010, 440, k, k in ai)
        lab = "1" if k in ai else "0"
        b.append(text(1505, y0 + k * (lh + g) + lh / 2 + 11, lab, 32, BLUE if k in ai else MUTED, "middle", "bold"))
    mid = y0 + (n * (lh + g) - g) / 2
    b.append(f'<rect x="660" y="{mid - 60}" width="240" height="120" rx="12" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    b.append(text(780, mid + 10, "Detector", 30, INK, "middle", "bold"))
    for x1, x2 in ((575, 650), (910, 985)):
        b.append(f'<line x1="{x1}" y1="{mid}" x2="{x2 - 12}" y2="{mid}" stroke="{INK}" stroke-width="2.5"/>')
        b.append(f'<path d="M{x2},{mid} L{x2 - 16},{mid - 9} L{x2 - 16},{mid + 9} Z" fill="{INK}"/>')
    b.append(text(330, 150, "Article", 28, SEC, "middle"))
    b.append(text(1230, 150, "Prediction", 28, SEC, "middle"))
    b.append(text(1505, 150, "Label", 28, SEC, "middle"))
    save("task_line_level", b)


# ---------------------------------------------------------------- Fig: funnel 274K -> 10K
def funnel():
    rows = [("Raw articles", 274105, GRAY), ("Filtered", 118521, GRAY), ("Sampled", 12000, GRAY), ("Final", 10000, BLUE)]
    b, x0, maxw, h, step, y0 = [], 360, 1000, 92, 150, 190
    for i, (lab, v, c) in enumerate(rows):
        y = y0 + i * step; w = maxw * v / rows[0][1]
        b.append(text(x0 - 28, y + h / 2 + 11, lab, 32, INK, "end"))
        b.append(hbar(x0, y, w, h, c))
        b.append(text(x0 + w + 20, y + h / 2 + 11, f"{v:,}", 32, INK, "start", "bold"))
    b.append(f'<line x1="{x0}" y1="{y0 - 30}" x2="{x0}" y2="{y0 + 3 * step + h + 30}" stroke="{MUTED}" stroke-width="2"/>')
    save("pipeline_funnel", b)


# ---------------------------------------------------------------- Fig: generators
def generators():
    """Top: composition of all 10,000 articles by source. Below: articles per generator, grouped by provider."""
    groups = [("GPT-6", "#10a37f", [("Luna", 2000), ("Sol", 2000), ("Astra", 500)]),
              ("Claude", "#d97757", [("Sonnet 5.5", 2000), ("Opus 5.5", 500)]),
              ("Gemini", "#4285f4", [("4 Argon", 1000)]),
              ("Human", "#8a877e", [("", 2000)])]
    b, total = [], sum(v for _, _, rows in groups for _, v in rows)
    # composition bar
    x0, wtot, y0, h0, sep = 380, 1050, 70, 64, 4
    x = x0
    for name, c, rows in groups:
        v = sum(n for _, n in rows); w = wtot * v / total
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{w - sep:.1f}" height="{h0}" rx="5" fill="{c}"/>')
        b.append(text(x + (w - sep) / 2, y0 + h0 / 2 + 10, f"{v:,}", 28, "#ffffff", "middle", "bold"))
        x += w
    b.append(text(x0 - 28, y0 + h0 / 2 + 10, "All articles", 28, INK, "end"))
    b.append(text(x0 + wtot + 16, y0 + h0 / 2 + 10, f"{total:,}", 30, INK, "start", "bold"))
    # per-generator bars
    xb, maxw, h, step, gap, y = 380, 950, 52, 70, 26, 225
    for name, c, rows in groups:
        gy = y
        for lab, v in rows:
            w = maxw * v / 2000
            if lab:
                b.append(text(xb - 22, y + h / 2 + 10, lab, 28, INK, "end"))
            b.append(hbar(xb, y, w, h, c))
            b.append(text(xb + w + 16, y + h / 2 + 10, f"{v:,}", 28, INK, "start", "bold"))
            y += step
        gh = y - step + h - gy
        b.append(f'<rect x="40" y="{gy + gh / 2 - 22}" width="10" height="44" rx="3" fill="{c}"/>')
        b.append(text(64, gy + gh / 2 + 11, name, 30, INK, "start", "bold"))
        y += gap
    b.append(f'<line x1="{xb}" y1="205" x2="{xb}" y2="{y - gap - step + h + 20}" stroke="{MUTED}" stroke-width="2"/>')
    save("generators", b)


# ---------------------------------------------------------------- Fig: replacements per review round
def review_rounds():
    vals = [104, 110, 65, 188, 61, 81, 31, 38, 78, 4, 5, 9, 4]
    L, R, T, B, top = 200, 1540, 120, 740, 200
    y = lambda v: B - v / top * (B - T)
    b = []
    for t in range(0, top + 1, 50):
        b.append(f'<line x1="{L}" x2="{R}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 16, y(t) + 9, str(t), 26, MUTED, "end"))
    gw = (R - L) / len(vals); bw = gw * 0.62
    for i, v in enumerate(vals):
        cx = L + gw * (i + 0.5)
        b.append(vbar(cx - bw / 2, B, y(v), bw, BLUE))
        b.append(text(cx, y(v) - 12, str(v), 26, INK, "middle", "bold"))
        b.append(text(cx, B + 40, str(i + 2), 28, INK, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    b.append(text((L + R) / 2, B + 100, "Review round", 30, SEC, "middle"))
    b.append(text(70, (T + B) / 2, "Replaced articles", 30, SEC, "middle", extra=f'transform="rotate(-90 70 {(T + B) / 2:.1f})"'))
    save("review_replacements", b)


# ---------------------------------------------------------------- Fig: same detector, harder task
def difficulty():
    L, R, T, B, lo, hi = 420, 1180, 140, 720, 0.5, 1.0
    y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = []
    for k in range(6):
        v = lo + 0.1 * k
        b.append(f'<line x1="{L}" x2="{R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        b.append(text(L - 16, y(v) + 9, f"{v:.1f}", 26, MUTED, "end"))
    bars = [("LEDE", "document-level", 0.9996, "0.9996", GRAY), ("Ours", "line-level", 0.730, "0.730", BLUE)]
    bw = 220
    for i, (name, sub, v, lab, c) in enumerate(bars):
        cx = L + (R - L) * (0.28 + 0.44 * i)
        b.append(vbar(cx - bw / 2, B, y(v), bw, c))
        b.append(text(cx, y(v) - 16, lab, 32, INK, "middle", "bold"))
        b.append(text(cx, B + 46, name, 32, INK, "middle", "bold"))
        b.append(text(cx, B + 86, sub, 26, SEC, "middle"))
    b.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="{MUTED}" stroke-width="2"/>')
    b.append(text(L - 110, (T + B) / 2, "AUROC", 30, SEC, "middle", extra=f'transform="rotate(-90 {L - 110} {(T + B) / 2:.1f})"'))
    save("difficulty_lede_vs_ours", b)


def composition():
    """Single bar of all 10,000 articles by source, with a bracket and a two-line label above each segment."""
    segs = [("GPT-6", "Luna 2,000 · Sol 2,000 · Astra 500", 4500, "#10a37f"),
            ("Claude 5.5", "Sonnet 2,000 · Opus 500", 2500, "#d97757"),
            ("Gemini 4", "Argon 1,000", 1000, "#4285f4"),
            ("Human", "AI-Hub original", 2000, "#8a877e")]
    Wc, Hc = 1600, 360
    x0, wtot, sep, yb, hb, yk = 40, 1520, 8, 196, 96, 136
    total = sum(v for *_, v, _ in segs)
    b = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wc}" height="{Hc}" viewBox="0 0 {Wc} {Hc}">',
         f'<rect width="{Wc}" height="{Hc}" fill="#ffffff"/>']
    x = x0
    for name, sub, v, c in segs:
        w = wtot * v / total - sep; cx = x + w / 2
        b.append(f'<rect x="{x:.1f}" y="{yb}" width="{w:.1f}" height="{hb}" rx="6" fill="{c}"/>')
        b.append(text(cx, yb + hb / 2 + 13, f"{v:,}", 38, "#ffffff", "middle", "bold"))
        b.append(f'<path d="M{x + 2:.1f},{yk - 14} V{yk + 14} M{x + 2:.1f},{yk} H{x + w - 2:.1f} M{x + w - 2:.1f},{yk - 14} V{yk + 14}" '
                 f'stroke="{INK}" stroke-width="3" fill="none"/>')
        b.append(text(cx, yk - 62, name, 32, INK, "middle", "bold"))
        b.append(text(cx, yk - 26, sub, 23, SEC, "middle"))
        x += w + sep
    b.append(text(x0 + wtot, yb + hb + 56, f"Total {total:,} articles", 26, SEC, "end"))
    b.append("</svg>")
    open(os.path.join(HERE, "composition.svg"), "w", encoding="utf-8").write("\n".join(b))


def intro():
    """Human / fully AI / partially AI-edited articles: document-level verdicts vs. our line-level question."""
    b, n, lh, g, y0, cw = [], 8, 46, 12, 230, 300
    cols = [("Human-written", set(), "Human"), ("Fully AI-generated", set(range(n)), "AI"),
            ("Partially AI-edited", {3, 4, 5}, "Which lines?")]
    lens = [0.92, 0.78, 0.86, 0.95, 0.70, 0.88, 0.81, 0.60]
    xs = [140, 560, 1040]
    for ci, ((name, ai, verdict), x) in enumerate(zip(cols, xs)):
        for k in range(n):
            y = y0 + k * (lh + g); on = k in ai
            fill, stroke, ink = (BLUE, BLUE, "#ffffff") if on else (LIGHT, EDGE, "#bdbbb3")
            b.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{lh}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
            b.append(f'<rect x="{x + 18}" y="{y + lh / 2 - 4}" width="{(cw - 36) * lens[k]:.1f}" height="8" rx="4" fill="{ink}" opacity="0.85"/>')
            if ci == 2:
                b.append(text(x + cw + 34, y + lh / 2 + 10, "1" if on else "0", 28, BLUE if on else MUTED, "middle", "bold"))
        bottom = y0 + n * (lh + g) - g
        b.append(text(x + cw / 2, y0 - 22, name, 30, INK, "middle", "bold"))
        pill_w = 150 if ci < 2 else 250
        pc = BLUE if ci == 2 else "#ffffff"
        b.append(f'<rect x="{x + cw / 2 - pill_w / 2}" y="{bottom + 34}" width="{pill_w}" height="56" rx="28" '
                 f'fill="{pc}" stroke="{BLUE if ci == 2 else INK}" stroke-width="2"/>')
        b.append(text(x + cw / 2, bottom + 72, verdict, 28, "#ffffff" if ci == 2 else INK, "middle", "bold"))
    # focus frame around our case
    b.append(f'<rect x="{xs[2] - 30}" y="{y0 - 70}" width="{cw + 110}" height="{n * (lh + g) - g + 200}" rx="16" '
             f'fill="none" stroke="{BLUE}" stroke-width="3" stroke-dasharray="12 8"/>')
    # brackets on top
    for x1, x2, lab in ((xs[0], xs[1] + cw, "Previous work: document-level"), (xs[2] - 30, xs[2] + cw + 80, "Our task: line-level")):
        yk = 110
        b.append(f'<path d="M{x1},{yk + 14} V{yk} H{x2} V{yk + 14}" stroke="{INK if x1 == xs[0] else BLUE}" stroke-width="3" fill="none"/>')
        b.append(text((x1 + x2) / 2, yk - 20, lab, 30, INK if x1 == xs[0] else BLUE, "middle", "bold"))
    save("intro_task", b)


for f in (task, funnel, generators, review_rounds, difficulty, composition, intro):
    f()
print("ok")
