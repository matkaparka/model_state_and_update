"""Draw the 50-update replay experiment from its frozen stream-level analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MANUSCRIPT = Path(__file__).resolve().parents[1]
INPUT = MANUSCRIPT.parent / "mir" / "runs" / "addon_a4" / "a4_analysis.json"
OUTPUT = MANUSCRIPT / "out" / "figures" / "fig_replay_block.pdf"
READS = (1, 10, 50, 60)
POS = np.arange(len(READS), dtype=float)
METRICS = (
    ("main", "Equal-weight score", "#202020", "o", "solid", 0.0),
    ("old", "Old classes", "#0072B2", "s", "dashed", -0.11),
    ("cur", "Current classes", "#B64B10", "^", "dotted", 0.11),
)


def main():
    summary = json.loads(INPUT.read_text(encoding="utf-8"))["a4b"]["summary"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95))
    panels = (
        ("delta_mir", "(a) Own MIR minus random"),
        ("delta_match", "(b) Own MIR minus swapped"),
    )
    for ax, (contrast, title) in zip(axes, panels):
        ax.axvspan(2.0, 3.38, color="#eeeeee", zorder=0)
        ax.axhline(0, color="#707070", lw=0.65, zorder=1)
        ax.axvline(2.0, color="#888888", lw=0.75, linestyle="--", zorder=1)
        for key, label, colour, marker, style, offset in METRICS:
            cells = [summary[f"{contrast}:{step}:{key}"] for step in READS]
            means = np.array([c["mean"] for c in cells]) * 100
            lo, hi = np.array([c["boot95"] for c in cells]).T * 100
            ax.errorbar(POS + offset, means, yerr=[means - lo, hi - means],
                        color=colour, fmt=marker, linestyle=style, markersize=3.8, lw=1.2,
                        capsize=2.2, elinewidth=0.85, label=label, zorder=4 if key == "main" else 3)
        ax.set_xlim(-0.38, 3.38)
        ax.set_xticks(POS)
        ax.set_xticklabels(["1", "10", "50", "60"])
        ax.tick_params(length=3, width=0.7)
        ax.set_xlabel("Updates since fork (not to scale)")
        ax.set_title(title, loc="left", fontsize=8.8, weight="bold")
        ax.spines["left"].set_color("#606060")
        ax.spines["bottom"].set_color("#606060")
    axes[0].set_ylabel("Difference (percentage points)")
    axes[0].set_yticks([-8, -4, 0, 4, 8])
    axes[0].set_ylim(-10.2, 9.2)
    axes[1].set_yticks([-2, -1, 0, 1])
    axes[1].set_ylim(-2.25, 1.55)
    axes[0].text(2.69, -9.6, "random\nreplay", color="#555555", fontsize=7, ha="center", va="bottom")
    axes[1].text(2.69, -2.10, "random\nreplay", color="#555555", fontsize=7, ha="center", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.5, handlelength=2.0)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.78, bottom=0.18, wspace=0.22)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(MANUSCRIPT / "out" / "fig_replay_block.png", dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
