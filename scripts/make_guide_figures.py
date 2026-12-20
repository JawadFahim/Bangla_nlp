"""Recreate the two measured-result figures used by guide.md.

The all-12 values are transcribed from improvement.md Part A. The base-10 and
zero-shot values are from results.md and the saved base-10 report. These are
historical measurements, not estimates of the unfinished adaptation sweep.
"""

from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "reports" / "guide_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def baseline_figure():
    names = ["Published BRDialect", "Our all-12 model"]
    wer = [0.741, 0.6645]
    cer = [0.406, 0.3662]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    width = 0.3
    a = ax.bar(x - width / 2, wer, width, label="WER", color="#284b63")
    b = ax.bar(x + width / 2, cer, width, label="CER", color="#d68c45")
    ax.bar_label(a, fmt="%.3f", padding=4)
    ax.bar_label(b, fmt="%.3f", padding=4)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 0.86)
    ax.set_ylabel("Error rate (lower is better)")
    ax.set_title("Original 12-dialect test: published result and thesis baseline")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "baseline_comparison.png", dpi=160)
    plt.close(fig)


def unseen_figure():
    names = ["Chittagong", "Rangpur"]
    upper = [0.7961, 0.7034]
    zero = [0.8629, 0.7621]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    width = 0.32
    a = ax.bar(x - width / 2, zero, width, label="Base-10, zero-shot (M0)", color="#b65f4a")
    b = ax.bar(x + width / 2, upper, width, label="All-12 reference", color="#397a73")
    ax.bar_label(a, fmt="%.3f", padding=4)
    ax.bar_label(b, fmt="%.3f", padding=4)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Word error rate (lower is better)")
    ax.set_title("Held-out dialects before adaptation")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "unseen_zero_shot.png", dpi=160)
    plt.close(fig)


def bengali_chart(filename, title, groups, series, colors):
    """Write real Unicode text so an SVG viewer can shape Bengali with its font."""
    width, height = 920, 440
    left, bottom, chart_height = 95, 350, 275
    group_x = [290, 650]
    bar_width = 106
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text { font-family: "Nirmala UI", "Kalpurush", sans-serif; fill: #202a33; }'
        '.title { font-size: 27px; font-weight: 600; } .label { font-size: 21px; }'
        '.number { font-size: 19px; font-family: Arial, sans-serif; } .legend { font-size: 18px; }</style>',
        f'<text x="460" y="40" text-anchor="middle" class="title">{escape(title)}</text>',
        f'<line x1="{left}" y1="{bottom}" x2="870" y2="{bottom}" stroke="#667" stroke-width="2"/>',
        '<text x="70" y="355" text-anchor="end" class="number">0</text>',
        '<text x="70" y="82" text-anchor="end" class="number">1.0</text>',
        '<line x1="95" y1="75" x2="870" y2="75" stroke="#e8ebed"/>',
    ]
    for j, (name, values) in enumerate(series):
        legend_x = 200 + j * 350
        lines.append(f'<rect x="{legend_x}" y="55" width="19" height="19" fill="{colors[j]}"/>')
        lines.append(f'<text x="{legend_x + 28}" y="72" class="legend">{escape(name)}</text>')
        for i, value in enumerate(values):
            x = group_x[i] + (j - 0.5) * bar_width
            bar_h = value * chart_height
            y = bottom - bar_h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" height="{bar_h:.1f}" fill="{colors[j]}"/>')
            lines.append(f'<text x="{x + bar_width / 2:.1f}" y="{y - 9:.1f}" text-anchor="middle" class="number">{value:.3f}</text>')
    for i, group in enumerate(groups):
        lines.append(f'<text x="{group_x[i] + bar_width / 2:.1f}" y="390" text-anchor="middle" class="label">{escape(group)}</text>')
    lines.append('<text x="460" y="425" text-anchor="middle" class="label">ভুলের হার — কম হলে ভালো</text>')
    lines.append('</svg>')
    (OUT / filename).write_text("\n".join(lines), encoding="utf-8")


def bengali_figures():
    bengali_chart(
        "baseline_comparison_bn.svg",
        "১২ অঞ্চলের পরীক্ষায় শব্দ ও অক্ষরভিত্তিক ভুল",
        ["প্রকাশিত BRDialect", "আমার ১২-অঞ্চলের মডেল"],
        [("শব্দভিত্তিক WER", [0.741, 0.6645]), ("অক্ষরভিত্তিক CER", [0.406, 0.3662])],
        ["#284b63", "#d68c45"],
    )
    bengali_chart(
        "unseen_zero_shot_bn.svg",
        "মানিয়ে নেওয়ার আগে দুই অঞ্চলে ভুলের হার",
        ["চট্টগ্রাম", "রংপুর"],
        [("১০-অঞ্চলের মডেল (M0)", [0.8629, 0.7621]), ("১২-অঞ্চলের মডেল", [0.7961, 0.7034])],
        ["#b65f4a", "#397a73"],
    )


if __name__ == "__main__":
    baseline_figure()
    unseen_figure()
    bengali_figures()
    print(f"Wrote figures to {OUT}")
