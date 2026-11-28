"""Draw the MLP horizon and pre-admission reader comparisons from the frozen analyses."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MANUSCRIPT = Path(__file__).resolve().parents[1]
ROOT = MANUSCRIPT.parent


def main():
    mlp = json.loads((ROOT / "mlp/addon/runs/a1/a1_analysis.json").read_text(encoding="utf-8"))
    memory = json.loads((ROOT / "capacity/runs/addon/a23_analysis.json").read_text(encoding="utf-8"))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.9, 2.85), gridspec_kw={"width_ratios": [1.05, 1]},
        layout="constrained",
    )
    horizons = [0, 2, 4, 8, 16]
    for source, marker, color, legend in (
        ("S1-W8", "s", "#2866a5", "Minibatch order"),
        ("S3-W4", "o", "#af4e22", "Different initial weights"),
    ):
        cells = [mlp["confirm"][source]["cells"][str(n)]["0.001"] for n in horizons]
        means = [cell["plug_in_mean"] for cell in cells]
        intervals = [cell["plug_in_boot95"] for cell in cells]
        left.errorbar(
            horizons, means, yerr=[[m - lo for m, (lo, _) in zip(means, intervals)],
                                  [hi - m for m, (_, hi) in zip(means, intervals)]],
            color=color, marker=marker, label=legend, lw=1.3, markersize=4, capsize=2.5,
        )
    left.set(title="(a) MLP choice margin by horizon", xlabel="Further writes", ylabel="Net utility",
             ylim=(-0.00008, 0.00208))
    left.set_xticks(horizons)
    left.set_yticks([0, 0.0005, 0.0010, 0.0015, 0.0020])
    left.legend(loc="upper right", fontsize=8, frameon=False)
    left.grid(axis="y", color="0.88", lw=0.6)

    reader = memory["a2"]["e2"]
    for y, name, required, note in [
        (1, "real_minus_swapped", 0.0, "threshold 0"),
        (0, "real_minus_public", 0.01, "threshold 0.01"),
    ]:
        stat = reader[name]
        mid = stat["est"]
        right.errorbar(mid, y, xerr=[[mid - stat["lo"]], [stat["hi"] - mid]],
                       fmt="o", color="#274d74", lw=1.7, markersize=5, capsize=4)
        right.vlines(required, y - 0.25, y + 0.25, colors="0.35", linestyles="dashed", lw=1.3)
        right.text(required + 0.0004, y + 0.27, note, color="0.30", fontsize=7.5, ha="left", va="bottom")
    right.set(title="(b) Memory pre-write reader", xlabel="Difference in net utility", ylim=(-0.55, 1.55))
    right.set_yticks([0, 1], ["Own minus\npublic", "Own minus\nswapped"])
    right.set_xlim(-0.001, 0.0215)
    right.set_xticks([0, 0.005, 0.01, 0.015, 0.02], ["0", "0.005", "0.010", "0.015", "0.020"])
    right.grid(axis="x", color="0.90", lw=0.6)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(9.5)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(8.5)
        ax.yaxis.label.set_size(8.5)
    fig.savefig(MANUSCRIPT / "out/figures/fig_writing_forks.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(MANUSCRIPT / "out/fig_writing_forks.png", dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
