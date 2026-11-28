"""Figure for the miniImageNet confirmation report: the five pre-registered contrasts at the three readouts (0, 10 and
32 follow-up updates; 32 is the primary endpoint), from RUN_DIR/analysis.json written by mir_analysis.py --confirm.
Presentation only; it reads the locked analysis output and computes nothing new.

  python fig_endpoints.py RUN_DIR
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

SURF, INK, INK2, GRID, BAND = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#efeeea'
SERIES = {0: ('#eb6834', '决策步后立即（0）'), 10: ('#1baf7a', '第 10 次后续更新'), 32: ('#2a78d6', '第 32 次（主终点）')}
ROWS = (('own-swap', '自身 − 互换（主比较）'), ('own-public', '自身 − 公开规则'), ('own-random', '自身 − 随机'),
        ('swap-random', '互换 − 随机'), ('public-random', '公开规则 − 随机'))
PREFIX = {0: 'immediate_main:', 10: 'after10_main:', 32: 'main:'}


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9.5})


def draw(a: dict, out: Path):
    f, tau = a['forks']['summary'], a['tau'] * 100
    n = a['forks']['variance_components_own_swap']['design']['streams']
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), facecolor=SURF, sharey=True)
    ys = np.arange(len(ROWS))[::-1]
    for ax, upd in zip(axes, (0, 10, 32)):
        color, title = SERIES[upd]
        ax.set_facecolor(SURF)
        ax.axvspan(-tau, tau, color=BAND, zorder=0)
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        vals = []
        for y, (k, _) in zip(ys, ROWS):
            s = f[PREFIX[upd] + k]
            m, (lo, hi) = s['mean'] * 100, np.array(s['boot95']) * 100
            vals += [lo, hi]
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o', ms=5.5, color=color, ecolor=color,
                        elinewidth=1.6, capsize=3, zorder=3)
            ax.annotate(f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]', (hi, y), xytext=(5, 0), textcoords='offset points',
                        va='center', fontsize=7.8, color=INK, zorder=4,
                        bbox=dict(boxstyle='square,pad=0.12', facecolor=SURF, edgecolor='none'))
        lo_all, hi_all = min(vals + [-tau]), max(vals + [tau])
        span = hi_all - lo_all
        ax.set_xlim(lo_all - 0.08 * span, hi_all + 0.75 * span)
        ax.set_title(title, color=INK, fontsize=10, loc='left')
        ax.set_xlabel('主分数之差（百分点）')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(ys, [lab for _, lab in ROWS])
    axes[0].set_ylim(-0.6, len(ROWS) - 0.4)
    fig.suptitle(f'miniImageNet 变体确认：五项对比在三个读数时点（{n} 条确认流，95% 重抽区间；灰带为 ±{tau:.1f} 的实用门槛）',
                 x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    a = json.loads((run / 'analysis.json').read_text(encoding='utf-8'))
    setup()
    draw(a, run / 'fig_endpoints.png')
    print('wrote', run / 'fig_endpoints.png')


if __name__ == '__main__':
    main()
