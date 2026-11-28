"""A1 figure: the leverage–dilution boundary on the 64 confirmation families (mlp/addon/PLAN_A1.md §5). Reads
runs/a1/a1_analysis.json (written by the frozen a1_run.py) and computes nothing new.

  python fig_a1.py ../runs/a1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SERIES = (('S1-W8', '#2a78d6', 'S1：第 7 步小批顺序（原设置）'), ('S3-W4', '#eb6834', 'S3：两份初始化，宽 4，第 8 步 6 步写入'))
LS = (0, 2, 4, 8, 16)


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9.5})


def draw(a: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), facecolor=SURF)
    x = np.arange(len(LS))
    ax = axes[0]
    for off, (name, color, label) in zip((-0.08, 0.08), SERIES):
        cells = a['confirm'][name]['cells']
        m = np.array([cells[str(L)]['0.001']['plug_in_mean'] for L in LS]) * 1000
        lo = np.array([cells[str(L)]['0.001']['plug_in_boot95'][0] for L in LS]) * 1000
        hi = np.array([cells[str(L)]['0.001']['plug_in_boot95'][1] for L in LS]) * 1000
        ax.errorbar(x + off, m, yerr=[m - lo, hi - m], fmt='o-', ms=5, lw=1.6, color=color, ecolor=color, capsize=3,
                    label=label)
        ax.annotate(f'{m[0]:.2f}', (x[0] + off, hi[0]), xytext=(0, 4), textcoords='offset points', ha='center',
                    fontsize=8, color=INK)
    ax.set_title('余量点估计与家族自助 95% 区间（单位：0.001）', loc='left', fontsize=10, color=INK)
    ax.set_ylabel('知道状态的选择余量（0.001 净效用）')
    ax2 = axes[1]
    for off, (name, color, label) in zip((-0.08, 0.08), SERIES):
        cells = a['confirm'][name]['cells']
        ub = np.array([cells[str(L)]['0.001']['UB'] for L in LS]) * 1000
        lb = np.array([cells[str(L)]['0.001']['LB'] for L in LS]) * 1000
        ax2.vlines(x + off, lb, ub, color=color, lw=2.2, label=label)
        ax2.plot(x + off, ub, 'v', color=color, ms=6)
        ax2.plot(x + off, lb, '^', color=color, ms=6)
    ax2.axhline(10, color=INK2, lw=1, ls='--')
    ax2.annotate('δ = 0.01', (len(LS) - 0.6, 10), xytext=(0, 4), textcoords='offset points', ha='right', fontsize=8.5,
                 color=INK2)
    ax2.set_title('判定用的界：LB 单侧 95% 下限（▲）到 UB 单侧 95% 上限（▼）', loc='left', fontsize=10, color=INK)
    ax2.set_ylabel('0.001 净效用')
    for a_ in axes:
        a_.set_facecolor(SURF)
        a_.set_xticks(x, [str(L) for L in LS])
        a_.set_xlabel('第 8 步决定之后、评估之前的交替写次数 L')
        a_.grid(axis='y', color=GRID, lw=0.8)
        a_.set_axisbelow(True)
        for sp in ('top', 'right'):
            a_.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper right')
    fig.suptitle('A1 双头 MLP：64 个确认家族 × 16 份共同未来，λ = 0.001', x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    a = json.loads((run / 'a1_analysis.json').read_text(encoding='utf-8'))
    setup()
    draw(a, run / 'fig_a1_boundary.png')
    print('wrote', run / 'fig_a1_boundary.png')


if __name__ == '__main__':
    main()
