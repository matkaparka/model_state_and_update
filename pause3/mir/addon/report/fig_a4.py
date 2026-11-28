"""A4 figures from runs/addon_a4/a4_analysis.json (written by the frozen a4_analysis.py); presentation only.

  python fig_a4.py ../../runs/addon_a4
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
BLUE, ORANGE, GREEN, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#8a5cd0'
DATASETS = (('a4a_c10', 'Split CIFAR-10（15 条开发流）'), ('a4a_mini', 'miniImageNet 变体（15 条确认流）'))
CONTRASTS = (('ER-BN - ER', 'ER-BN − ER：只差滑动统计（权重逐位相同）'),
             ('MIR-clean - ER', 'MIR-clean − ER：去掉副作用后的检索'),
             ('MIR-orig - MIR-clean', 'MIR-orig − MIR-clean：MIR 下的滑动统计'),
             ('MIR-orig - ER', 'MIR-orig − ER：作者实现的整流差'),
             ('MIR-clean+recal - MIR-orig', '记忆库重校准的 MIR-clean − MIR-orig'),
             ('ER+recal - ER-BN', '记忆库重校准的 ER − ER-BN'))
QUANTS = (('final_acc', '流末平均准确率'), ('peak_old', '旧任务历史峰值'), ('end_old', '旧任务流末准确率'))
B_LINES = (('delta_mir', 'Own − Random（Δ_MIR）', BLUE), ('delta_match', 'Own − Swapped（Δ_match）', ORANGE),
           ('delta_borrow', 'Swapped − Random（Δ_borrow）', GREEN), ('own_public', 'Own − Public', VIOLET))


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


def fig_factorial(a: dict, out: Path):
    present = [(k, t) for k, t in DATASETS if k in a]
    fig, axes = plt.subplots(1, len(QUANTS), figsize=(13.0, 1.5 + 0.55 * len(CONTRASTS)), facecolor=SURF)
    colors = (BLUE, ORANGE)
    ys = np.arange(len(CONTRASTS))[::-1]
    for i, (ax, (q, qname)) in enumerate(zip(axes, QUANTS)):
        style(ax)
        ax.axvline(0, color=INK2, lw=0.8)
        for d, ((k, title), color) in enumerate(zip(present, colors)):
            off = -(d - (len(present) - 1) / 2) * 0.26
            for y, (c, _) in zip(ys, CONTRASTS):
                s = a[k]['contrasts'][c][q]
                m, (lo, hi) = s['mean'] * 100, np.array(s['t95']) * 100
                ax.errorbar(m, y + off, xerr=[[m - lo], [hi - m]], fmt='o', ms=4.8, color=color, ecolor=color,
                            elinewidth=1.5, capsize=2.5, label=title if y == ys[0] else None)
        ax.set_title(qname, loc='left', fontsize=10, color=INK)
        ax.set_xlabel('配对差（百分点，95% t 区间）')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(CONTRASTS) - 0.4)
        ax.set_yticks(ys, [lab for _, lab in CONTRASTS] if i == 0 else [''] * len(ys))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, loc='upper left', bbox_to_anchor=(0.30, 0.93), ncol=2)
    fig.suptitle('A4a：批归一化滑动统计与 MIR 检索的 2×2 析因', x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.30, right=0.99, top=0.80, bottom=0.14, wspace=0.10)
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def fig_blocks(b: dict, out: Path):
    reads = (1, 10, 50, 60)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), facecolor=SURF)
    for ax, (metric, title) in zip(axes, (('main', '等权主分数'), ('old', '旧类宏平均'), ('cur', '当前类宏平均'))):
        style(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvspan(2.5, 3.5, color=BAND, zorder=0)
        x = np.arange(len(reads))
        for i, (name, label, color) in enumerate(B_LINES):
            m = np.array([b['summary'][f'{name}:{r}:{metric}']['mean'] for r in reads]) * 100
            lo = np.array([b['summary'][f'{name}:{r}:{metric}']['boot95'][0] for r in reads]) * 100
            hi = np.array([b['summary'][f'{name}:{r}:{metric}']['boot95'][1] for r in reads]) * 100
            off = (i - 1.5) * 0.07
            ax.errorbar(x + off, m, yerr=[m - lo, hi - m], fmt='o-', ms=4.5, lw=1.4, color=color, ecolor=color,
                        capsize=2.5, label=label)
        ax.set_xticks(x, ['第 1 步', '第 10 步', '第 50 步\n（主终点）', '第 60 步\n（+10 步随机）'])
        ax.set_title(title, loc='left', fontsize=10, color=INK)
        ax.grid(axis='y', color=GRID, lw=0.8)
    axes[0].set_ylabel('差值（百分点，流重抽 95% 区间）')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, loc='upper left', bbox_to_anchor=(0.01, 0.92), ncol=4)
    fig.suptitle(f'A4b：连续 50 步干预的四臂对比（15 条新 CIFAR-10 流，{b["checkpoints"]} 个检查点，{b["mode"]} 方式）',
                 x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    a = json.loads((run / 'a4_analysis.json').read_text(encoding='utf-8'))
    setup()
    fig_factorial(a, run / 'fig_a4a_factorial.png')
    print('wrote', run / 'fig_a4a_factorial.png')
    if 'a4b' in a:
        fig_blocks(a['a4b'], run / 'fig_a4b_blocks.png')
        print('wrote', run / 'fig_a4b_blocks.png')


if __name__ == '__main__':
    main()
