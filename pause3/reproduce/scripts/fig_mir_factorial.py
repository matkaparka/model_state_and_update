"""Draw the 2x2 MIR batch-normalisation factorial decomposition from build/numbers.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MANUSCRIPT = Path(__file__).resolve().parents[1]
INPUT = MANUSCRIPT / "out" / "numbers.json"
OUTPUT = MANUSCRIPT / "out" / "figures" / "fig_mir_factorial.pdf"

ROWS = [
    ("ER-BN - ER", "Retain BN stats\n(uniform replay)", "#0072B2"),
    ("MIR-orig - MIR-clean", "Retain BN stats\n(MIR replay)", "#0072B2"),
    ("MIR-clean - ER", "MIR minus uniform\n(BN unchanged)", "#B64B10"),
    ("MIR-orig - ER-BN (post hoc)", "MIR minus uniform*\n(BN retained)", "#B64B10"),
    ("MIR-clean+recal - MIR-orig", "Memory BN recal.\nminus orig. MIR", "#2E7D32"),
]


def main():
    nums = json.loads(INPUT.read_text(encoding="utf-8"))["addon"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
    y = np.arange(len(ROWS))[::-1]
    panels = (
        ("a4a_c10", "(a) Split CIFAR-10 (15 streams)", (-3.3, 8.8), [-2, 0, 2, 4, 6, 8]),
        ("a4a_mini", "(b) miniImageNet variant (15 streams)", (-2.0, 2.35), [-2, -1, 0, 1, 2]),
    )
    for ax, (ds, title, xlim, xticks) in zip(axes, panels):
        data = nums[ds]
        ax.axvline(0, color="#606060", lw=0.8, zorder=1)
        ax.axhline(2.5, color="#d5d5d5", lw=0.7, linestyle=":", zorder=0)
        ax.axhline(0.5, color="#d5d5d5", lw=0.7, linestyle=":", zorder=0)
        for yi, (key, _, col) in zip(y, ROWS):
            s = data[key]
            m = s["mean"]
            lo, hi = s["t95"]
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col,
                        markersize=4.6, lw=1.5, capsize=3.0, zorder=3)
            dx = 0.22 if ds == "a4a_c10" else 0.08
            lbl = f"{m:+.2f}".replace("-", "\u2212")
            ax.text(hi + dx, yi, lbl, color="#222222", fontsize=7.5, va="center", ha="left")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.6, len(ROWS) - 0.4)
        ax.set_xlabel("Final accuracy change (percentage points)")
        ax.set_title(title, loc="left", fontsize=8.8, weight="bold")
        ax.grid(axis="x", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color("#606060")
        ax.spines["bottom"].set_color("#606060")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[1] for r in ROWS], fontsize=7.8)
    fig.subplots_adjust(left=0.22, right=0.99, top=0.88, bottom=0.19, wspace=0.12)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(MANUSCRIPT / "out" / "fig_mir_factorial.png", dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
