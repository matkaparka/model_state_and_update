"""A2/A3 figure from runs/addon/a23_analysis.json (written by the frozen cap_a23_analysis.py); presentation only.

  python fig_a23.py ../../runs/addon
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
BLUE, ORANGE, GREEN, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#8d8c88'


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9.5})


def style(ax):
    ax.set_facecolor(SURF)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)


def draw(a: dict, out: Path):
    panels = [('a2', 'disjoint', 'A2-Disjoint（自然双种子，淘汰交集 0/8）', BLUE),
              ('a2', 'targeted', 'A2-Targeted（半区残差 ×0.6）', ORANGE)]
    if 'a3' in a:
        panels.append(('a3', None, 'A3 确认组（32 前缀 × 8 份未来）', GREEN))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    style(ax)
    for i, (part, cond, label, color) in enumerate(panels):
        e = a[part]['e1'][cond]['0.001'] if cond else a[part]['e1']['0.001']
        per = sorted(r['UB'] for r in e['per_prefix'].values())
        m_hat = [r['M_hat'] for r in e['per_prefix'].values()]
        x = np.full(len(m_hat), i) + np.linspace(-0.25, 0.25, len(m_hat))
        ax.scatter(x, np.array(sorted(m_hat)) * 1000, s=14, color=color, alpha=0.8, zorder=3)
        lo, hi = (e['LB_lower95'], e['UB_upper95'])
        ax.vlines(i + 0.36, lo * 1000, hi * 1000, color=color, lw=2.4, zorder=2)
        ax.plot([i + 0.31, i + 0.41], [e['M_hat'] * 1000] * 2, color=INK, lw=1.6)
        ax.annotate(e['verdict'], (i + 0.36, hi * 1000), xytext=(0, 4), textcoords='offset points', ha='center',
                    fontsize=8.5, color=INK)
        _ = per
    ax.axhline(10, color=INK2, lw=1, ls='--')
    ax.annotate('δ = 0.01', (len(panels) - 0.5, 10), xytext=(0, 4), textcoords='offset points', ha='right',
                fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(panels)), [p[2] for p in panels], fontsize=8.5)
    ax.set_ylabel('0.001 净分')
    ax.set_title('逐前缀余量点估计（点）与 [LB 单侧 95% 下限, UB 单侧 95% 上限]（竖线）', loc='left', fontsize=9.5,
                 color=INK)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax2 = axes[1]
    style(ax2)
    e2 = a['a2']['e2']
    arms = (('real', '真实读数'), ('swapped', '互换读数'), ('public', '公开目录'), ('best_shared', '事后最佳共享'))
    base = e2['means']['public']
    vals = [(e2['means'][k] - base) * 100 for k, _ in arms]
    ax2.bar(range(len(arms)), vals, color=[ORANGE, GREY, BLUE, GREEN], width=0.55)
    for i, v in enumerate(vals):
        ax2.annotate(f'{v:+.2f}', (i, v), xytext=(0, 3 if v >= 0 else -11), textcoords='offset points', ha='center',
                     fontsize=8.5, color=INK)
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.axhline(1.0, color=INK2, lw=1, ls='--')
    ax2.set_xticks(range(len(arms)), [lab for _, lab in arms])
    rs, rp = e2['real_minus_swapped'], e2['real_minus_public']
    ax2.set_title(f'A2-Targeted 的 E2：相对公开目录的净分（百分点）\n真实−互换 {rs["est"]*100:+.2f} [{rs["lo"]*100:+.2f}, '
                  f'{rs["hi"]*100:+.2f}]；真实−公开 {rp["est"]*100:+.2f} [{rp["lo"]*100:+.2f}, {rp["hi"]*100:+.2f}]',
                  loc='left', fontsize=9.5, color=INK)
    ax2.grid(axis='y', color=GRID, lw=0.8)
    fig.suptitle('Qwen3-0.6B-Base 限容量写入：A2 机制对照与 A3 确认组（λ = 0.001，前缀整体重抽 10,000 次）', x=0.01, ha='left',
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    a = json.loads((run / 'a23_analysis.json').read_text(encoding='utf-8'))
    setup()
    draw(a, run / 'fig_a23.png')
    print('wrote', run / 'fig_a23.png')


if __name__ == '__main__':
    main()
