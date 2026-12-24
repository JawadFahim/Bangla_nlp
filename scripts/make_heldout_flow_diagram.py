"""Generate the technical held-out-dialect workflow diagram for guide.md.

This is a vector figure so its labels stay readable when enlarged. Statuses
reflect the saved notebook run and improvement.md's Part F step log reviewed
for guide.md; planned/blocked nodes are not presented as measured results.

Layout: a single vertical spine of six stages, read top to bottom. Stage 3
(the feature cache) forks into two independent paths — pretraining the
shared adapter (interrupted) and computing clip-selection scores (not
blocked by that interruption) — and stage 5 shows that both downstream
boxes depend on the interrupted one. Plain stage-to-stage arrows sit in the
small gap between each heading and its cards; headings are kept short so no
arrow ever has to cross a line of text.
"""

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "reports" / "guide_figures" / "heldout_phase_flow.svg"
WIDTH = 1600

LEFT, RIGHT, COLW, FULLW = 64, 816, 720, 1472
CARD_H = 210
MID_X = 800          # centre gap between the two columns; safe under every heading
XL, XR = 520, 1080   # off-centre rails used by the fork / blocked-dependency arrows

COLORS = {
    "done": "#087F75",
    "done_bg": "#E8F7F3",
    "blocked": "#A85D0B",
    "blocked_bg": "#FFF4E5",
    "ready": "#6653A8",
    "ready_bg": "#F2EDFC",
    "arrow": "#718DA2",
    "arrow_blocked": "#B6742F",
}

parts = [
    '<PLACEHOLDER_SVG_OPEN>',
    '<title id="title">Held-out dialect adaptation workflow</title>',
    '<desc id="desc">Six-stage flow from the base-10/held-out split through the zero-shot floor, the feature cache, a fork into interrupted adapter pretraining and unblocked selection-score computation, the budget sweep and active-learning loop that both depend on that pretraining step, and final validation, testing and reporting.</desc>',
    '<defs>',
    '<filter id="shadow" x="-10%" y="-20%" width="125%" height="145%"><feDropShadow dx="0" dy="5" stdDeviation="7" flood-color="#37536A" flood-opacity=".12"/></filter>',
    f'<marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M1 1 L11 6 L1 11 Z" fill="{COLORS["arrow"]}"/></marker>',
    f'<marker id="arrowBlocked" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M1 1 L11 6 L1 11 Z" fill="{COLORS["arrow_blocked"]}"/></marker>',
    '</defs>',
    '<style>',
    'text{font-family:Segoe UI,Arial,sans-serif;fill:#183047}',
    '.title{font-size:46px;font-weight:750;letter-spacing:-1px}',
    '.subtitle{font-size:24px;fill:#506779}',
    '.legend{font-size:20px;fill:#344E61}',
    '.section{font-size:26px;font-weight:700;fill:#315B84}',
    '.cardTitle{font-size:26px;font-weight:730}',
    '.body{font-size:21px;fill:#344E61}',
    '.status{font-size:16px;font-weight:750;letter-spacing:.8px}',
    '.tag{font-size:17px;font-weight:700}',
    '.foot{font-size:20px;fill:#506779}',
    '</style>',
    '<PLACEHOLDER_BG>',
    f'<rect x="0" y="0" width="{WIDTH}" height="15" fill="#087F75"/>',
    '<text x="64" y="80" class="title">How the held-out dialect study works</text>',
    '<text x="64" y="122" class="subtitle">RegSpeech12 \u2192 a ten-dialect base \u2192 controlled adaptation of Chittagong and Rangpur</text>',
]


def swatch(x, y, color, label):
    parts.append(f'<circle cx="{x}" cy="{y-6}" r="9" fill="{color}"/>')
    parts.append(f'<text x="{x+20}" y="{y}" class="legend">{escape(label)}</text>')


swatch(64, 165, COLORS["done"], "Done / measured")
swatch(420, 165, COLORS["blocked"], "Interrupted \u2014 blocks what follows")
swatch(900, 165, COLORS["ready"], "Code ready, or still to build")


def arrow(x1, y1, x2, y2, *, dashed=False, blocked=False):
    color = COLORS["arrow_blocked"] if blocked else COLORS["arrow"]
    marker = "arrowBlocked" if blocked else "arrow"
    dash = ' stroke-dasharray="11 8"' if dashed else ""
    parts.append(
        f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{color}" '
        f'stroke-width="3.5"{dash} marker-end="url(#{marker})"/>'
    )


def small_tag(x, y, label, color):
    parts.append(f'<text x="{x}" y="{y}" class="tag" text-anchor="middle" fill="{color}">{escape(label)}</text>')


def text(x, y, content, cls="body"):
    parts.append(f'<text x="{x}" y="{y}" class="{cls}">{escape(content)}</text>')


def card(x, y, w, heading, lines, status, tone):
    accent = COLORS[tone]
    bg = COLORS[f"{tone}_bg"]
    h = CARD_H
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="20" fill="white" filter="url(#shadow)"/>')
    parts.append(f'<rect x="{x}" y="{y}" width="9" height="{h}" rx="4" fill="{accent}"/>')
    parts.append(f'<rect x="{x+27}" y="{y+22}" width="{len(status)*10+32}" height="28" rx="14" fill="{bg}"/>')
    parts.append(f'<text x="{x+43}" y="{y+42}" class="status" fill="{accent}">{escape(status)}</text>')
    text(x + 28, y + 86, heading, "cardTitle")
    for i, value in enumerate(lines):
        text(x + 29, y + 126 + i * 30, value, "body")
    return y + h


def section(y, number, heading):
    parts.append(f'<circle cx="79" cy="{y-9}" r="17" fill="#315B84"/>')
    parts.append(f'<text x="79" y="{y-2}" text-anchor="middle" style="font-size:19px;fill:white;font-weight:700">{number}</text>')
    text(112, y, heading, "section")


def stage_header(prev_bottom, number, heading):
    """Place a short heading in the gap after prev_bottom; return (arrow_start_y, card_top_y)."""
    header_y = prev_bottom + 40
    section(header_y, number, heading)
    arrow_start = header_y + 16
    card_top = arrow_start + 40
    return arrow_start, card_top


# ---------------------------------------------------------------- stage 1
top1 = 240
section(210, "1", "Define the two splits")
bottom1 = card(
    LEFT, top1, COLW, "BASE-10 \u00b7 ten training dialects",
    [
        "14,606 train \u00b7 1,826 valid \u00b7 1,826 test clips",
        "Builds the backbone, character vocab, 5-gram LM",
        "No Chittagong/Rangpur text enters this split",
    ],
    "SPLIT VERIFIED", "done",
)
card(
    RIGHT, top1, COLW, "HELD OUT \u00b7 Chittagong & Rangpur",
    [
        "Pool 2,443 clips (11.4 h) \u00b7 valid 306 \u00b7 test 306",
        "Pool transcripts stay hidden until a clip is picked",
        "Valid picks settings; test is for final scores only",
    ],
    "SPLIT VERIFIED", "done",
)

# ---------------------------------------------------------------- stage 2
a2, top2 = stage_header(bottom1, "2", "Backbone, then the zero-shot floor")
arrow(MID_X, a2, MID_X, top2)
bottom2 = card(
    LEFT, top2, COLW, "BACKBONE + DECODER",
    [
        "IndicWav2Vec CTC, 15 epochs on base-10 audio",
        "5-gram KenLM from base-10 text only (0/8,248 leaked)",
        "Frozen afterward for every adapter method",
    ],
    "DONE", "done",
)
card(
    RIGHT, top2, COLW, "M0 \u00b7 ZERO-SHOT ON HELD-OUT TEST",
    [
        "306 clips, 0 labelled minutes: WER 0.8215, CER 0.4844",
        "Chittagong 0.8629 \u00b7 Rangpur 0.7621",
        "The floor every later budget must beat",
    ],
    "MEASURED", "done",
)
arrow(LEFT + COLW, top2 + CARD_H // 2, RIGHT, top2 + CARD_H // 2)

# ---------------------------------------------------------------- stage 3
a3, top3 = stage_header(bottom2, "3", "Cache features for everything downstream")
arrow(MID_X, a3, MID_X, top3)
bottom3 = card(
    LEFT, top3, FULLW, "CACHE FEATURES FOR THE HELD-OUT POOL",
    [
        "Frozen base-10 run over 3,055 clips \u2192 5.21 GB on disk",
        "Saves layer-16 input, CTC logits, pooled vectors",
        "Shortcut re-verified against the full model on 6 clips",
    ],
    "DONE", "done",
)

# ---------------------------------------------------------------- stage 4 (fork)
a4, top4 = stage_header(bottom3, "4", "The cache forks in two")
arrow(MID_X, a4, XL, top4)
arrow(MID_X, a4, XR, top4)
bottom4 = card(
    LEFT, top4, COLW, "PRETRAIN SHARED SD-FiLM ADAPTERS",
    [
        "Needed before M1 or M3 can learn anything useful",
        "Stopped at update 400 of a 4,000-update cap",
        "No adapters.pt saved \u2014 blocks the two boxes below",
    ],
    "INTERRUPTED", "blocked",
)
card(
    RIGHT, top4, COLW, "COMPUTE CLIP-SELECTION SCORES",
    [
        "Entropy (S1) \u00b7 diversity (S2) \u00b7 hybrid (S3/S4)",
        "Only needs the cache, not the pretrained adapters",
        "Ready to run now, independent of the left branch",
    ],
    "CODE READY", "ready",
)

# ---------------------------------------------------------------- stage 5 (blocked merge)
a5, top5 = stage_header(bottom4, "5", "Both still blocked")
arrow(XL, a5, XL, top5, dashed=True, blocked=True)
arrow(XL, a5, 1020, top5, dashed=True, blocked=True)
arrow(XR, a5, 1140, top5)
small_tag((XL + XR) // 2, a5 - 6, "blocked by stage 4's left box", COLORS["blocked"])
bottom5 = card(
    LEFT, top5, COLW, "SWEEP METHODS ACROSS BUDGETS",
    [
        "M0 none \u00b7 M1 embedding \u00b7 M2 plain adapter",
        "M3 SD-FiLM \u00b7 M4 top layers (60 & 120 min only)",
        "0/15/30/60/120 min, 3 seeds, cap 2,000 updates",
    ],
    "BLOCKED", "blocked",
)
card(
    RIGHT, top5, COLW, "ACTIVE-LEARNING LOOP (SIMULATED LABELLING)",
    [
        "S0 random vs. S1\u2013S4 from stage 4's right-hand scores",
        "Reveals 15\u219230\u219260\u2192120 min, re-scores the pool",
        "Retrains M3 each round \u2014 same blocked dependency",
    ],
    "BLOCKED", "blocked",
)

# ---------------------------------------------------------------- stage 6
a6, top6 = stage_header(bottom5, "6", "Validate, test, report")
arrow(XL, a6, XL, top6)
arrow(XR, a6, XR, top6)
bottom6 = card(
    LEFT, top6, COLW, "VALIDATE, THEN FINAL TEST",
    [
        "Held-out valid only: early-stop on greedy WER",
        "Held-out test touched once settings are fixed",
        "Every method compared to M0 with paired bootstrap CIs",
    ],
    "BLOCKED", "blocked",
)
card(
    RIGHT, top6, COLW, "REPORT + WHAT'S STILL MISSING",
    [
        "Inference notebook already works: stitched WER 0.779",
        "WER-vs-minutes plot and savings table: not drawn yet",
        "C1/M/U/X controls, B1/B2 baselines: not built yet",
    ],
    "PARTIAL", "ready",
)
arrow(LEFT + COLW, top6 + CARD_H // 2, RIGHT, top6 + CARD_H // 2)

# ---------------------------------------------------------------- footer
foot_y = bottom6 + 40
parts.append(f'<rect x="{LEFT}" y="{foot_y}" width="{FULLW}" height="57" rx="14" fill="#EAF2FA"/>')
text(
    LEFT + 24, foot_y + 37,
    "Reading rule: the amber dashed arrows are the only blocked edges, both traced back to stage 4's interrupted box; everything else is a normal, satisfied step.",
    "foot",
)
parts.append('</svg>')

HEIGHT = foot_y + 57 + 40
parts[0] = f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">'
for i, p in enumerate(parts):
    if p == '<PLACEHOLDER_BG>':
        parts[i] = f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#F8FBFD"/>'

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(parts), encoding="utf-8")
print(OUT, "height:", HEIGHT)
