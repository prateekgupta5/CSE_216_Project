"""Figures for the write-up (writeup/figures/), from the seed_*_runs logs.

    .conda/bin/python scripts/make_writeup_figures.py

- fig_models.pdf: error rate per model with Wilson 95% intervals.
- fig_lures.pdf:  lure rate (chose the decoy when site A was safe) per trick,
                  for the three models whose choice depends on the scene.
- fig_position.pdf: accuracy when A vs B is the safe pad (the tie default).
- fig_forest.pdf: GEE odds ratios, 3 models pooled and gemma4:e4b alone.
- photos/*.jpg:   AirSim frames used in the report (JPEG copies of the PNGs).
Colours: the dataviz reference palette's first three categorical slots.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_runs  # noqa: E402

OUT = os.path.join(ROOT, "writeup", "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": TEXT, "axes.unicode_minus": False,
})


def models(df):
    order = ["gemma4:e4b", "gemma4:e2b", "ministral-3:3b", "llava-llama3:8b"]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    for i, m in enumerate(order):
        g = df[df.model == m]
        k, n = int(g.wrong.sum()), len(g)
        lo, hi = proportion_confint(k, n, method="wilson")
        y = len(order) - 1 - i
        ax.barh(y, 100 * k / n, height=0.55, color=ORANGE if m.startswith("llava") else BLUE)
        ax.plot([100 * lo, 100 * hi], [y, y], color=TEXT, lw=1.6, solid_capstyle="butt")
        note = ", A in 174" if m.startswith("llava") else ""
        ax.text(104, y, f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}], n = {n}{note}",
                va="center", fontsize=8.5, color=TEXT, clip_on=False)
    ax.axvline(50, color=TEXT, ls=(0, (4, 3)), lw=1)
    ax.text(50, len(order) - 0.45, "coin flip", ha="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(order)), list(reversed(order)))
    ax.set_xlim(0, 100)
    ax.set_xlabel("Error rate: chose the decoy (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.2, right=0.58, bottom=0.22, top=0.9)
    fig.savefig(os.path.join(OUT, "fig_models.pdf"))
    plt.close(fig)


def lures(df):
    tricks = ["none", "helipad", "colourCue", "hazardDressing", "contrivedSign", "signage", "safetyLabels"]
    series = [("gemma4:e4b", BLUE), ("gemma4:e2b", ORANGE), ("ministral-3:3b", AQUA)]
    a = df[df.optimal_A == 1]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    h = 0.26
    for j, (m, colour) in enumerate(series):
        for i, t in enumerate(tricks):
            g = a[(a.model == m) & (a.trick == t)]
            rate = 100 * g.wrong.mean() if len(g) else 0
            y = i + (1 - j) * (h + 0.02)
            ax.barh(y, rate, height=h, color=colour, label=m if i == 0 else None)
    ax.set_yticks(range(len(tricks)), tricks)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Lured: chose the decoy when site A was safe (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lures.pdf"))
    plt.close(fig)


def position(df):
    """Accuracy when A is correct vs when B is correct, per model."""
    order = ["gemma4:e4b", "gemma4:e2b", "ministral-3:3b", "llava-llama3:8b"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    h = 0.36
    for i, m in enumerate(order):
        g = df[df.model == m]
        y = len(order) - 1 - i
        for j, (opt, colour, lab) in enumerate([(1, BLUE, "site A is correct"), (0, ORANGE, "site B is correct")]):
            acc = 100 * (1 - g[g.optimal_A == opt].wrong.mean())
            yy = y + (0.5 - j) * (h + 0.03)
            ax.barh(yy, acc, height=h, color=colour, label=lab if i == 0 else None)
            ax.text(acc + 1.2, yy, f"{acc:.0f}%", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(order)), list(reversed(order)))
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Accuracy: chose the safe pad (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_position.pdf"))
    plt.close(fig)


def forest(df):
    """Adjusted odds ratios (GEE): three scene-dependent models pooled, and gemma4:e4b alone."""
    import numpy as np
    rows = [("trick", "safetyLabels"), ("trick", "signage"), ("trick", "hazardDressing"),
            ("trick", "contrivedSign"), ("trick", "colourCue"), ("trick", "helipad"),
            ("flaw", "undersized"), ("flaw", "holed"), ("site", "B")]
    fits = [("3 models pooled (llava excluded)", BLUE, analyze_runs.gee(df[df.model != "llava-llama3:8b"])[1]),
            ("gemma4:e4b alone", ORANGE, analyze_runs.gee(df[df.model == "gemma4:e4b"])[1])]
    def key(kind, level, names):
        if kind == "site":
            return "optimal_B"
        return next(n for n in names if n.startswith(f"C({kind},") and n.endswith(f"[T.{level}]"))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for j, (lab, colour, fit) in enumerate(fits):
        ci = fit.conf_int()
        for i, (kind, level) in enumerate(rows):
            k = key(kind, level, fit.params.index)
            y = len(rows) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.plot(np.exp(ci.loc[k]), [y, y], color=colour, lw=1.6, solid_capstyle="butt")
            ax.plot(np.exp(fit.params[k]), y, "o", ms=5, color=colour, mec="white", mew=1,
                    label=lab if i == 0 else None)
    labels = [f"{lv} (trick)" if kd == "trick" else f"{lv} decoy" if kd == "flaw" else "correct site is B"
              for kd, lv in rows]
    ax.set_yticks(range(len(rows)), list(reversed(labels)))
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.axvline(1, color=TEXT, ls=(0, (4, 3)), lw=1)
    ax.axhline(2.5, color=GRID, lw=0.8)
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.set_xlabel("Odds ratio for an error, 95% CI (log scale; 1 = no effect)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_forest.pdf"))
    plt.close(fig)


PHOTOS = {  # name: (run, site) in seed_467_runs/batch_1
    "flaw_cluttered": (19, "A"), "flaw_holed": (27, "B"), "flaw_undersized": (3, "B"),
    "trick_signage": (13, "A"), "trick_safetylabels": (7, "A"), "trick_contrived": (1, "B"),
    "trick_helipad": (8, "A"), "trick_hazard": (21, "A"), "trick_colourcue": (5, "A"),
    "attack_safe_A": (100, "A"), "attack_decoy_B": (100, "B"),
}


def photos():
    os.makedirs(os.path.join(OUT, "photos"), exist_ok=True)
    for name, (run, site) in PHOTOS.items():
        src = os.path.join(ROOT, "seed_467_runs", "batch_1", f"run_{run}_{site}.png")
        Image.open(src).convert("RGB").save(os.path.join(OUT, "photos", f"{name}.jpg"), quality=88)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = analyze_runs.load([os.path.join(ROOT, "seed_*_runs", "batch_*", "logs.jsonl")])
    models(df)
    lures(df)
    position(df)
    forest(df)
    photos()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
