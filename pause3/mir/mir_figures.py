"""Figures for the MIR CIFAR-10 dev report (mir/REPORT.md), drawn from RUN_DIR/analysis.json and the stream files.

  python mir_figures.py RUN_DIR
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
ARM = {'ER': '#2a78d6', 'ER-C': '#eb6834', 'MIR': '#1baf7a'}   # reference palette slots 1-3, fixed per arm
AUTHOR = dict(c10=({'ER': 41.3, 'MIR': 47.6}, '原论文表 2（M = 100）'),        # MIR paper, accuracy (%)
              mini=({'ER': 24.7, 'MIR': 25.2}, '原论文表 4（每类 100 个记忆，每批 3 次更新）'))
NAME = dict(c10=('CIFAR-10', '开发流'), mini=('timm/mini-imagenet 变体', '确认流'))


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9.5})


def fig_eligibility(a: dict, out: Path):
    e = a['eligibility']
    spec = a.get('spec', 'c10')
    ref, ref_label = AUTHOR.get(spec, ({}, ''))
    n = len(e['streams'])
    per = {k: np.array(v) * 100 for k, v in e['per_stream'].items()}
    arms = ('ER', 'ER-C', 'MIR')
    fig, ax = plt.subplots(figsize=(6.4, 4.3), facecolor=SURF)
    ax.set_facecolor(SURF)
    for i in range(len(per['ER'])):
        ax.plot(range(3), [per[k][i] for k in arms], color='#c9c8c3', lw=0.8, zorder=1)
    for x, k in enumerate(arms):
        ax.scatter(np.full(len(per[k]), x), per[k], s=18, color=ARM[k], alpha=0.75, zorder=2, linewidths=0)
        s = e['final_acc'][k]
        lo, hi = (np.array(a['eligibility']['final_acc'][k]['t95']) * 100)
        ax.errorbar(x + 0.13, s['mean'] * 100, yerr=[[s['mean'] * 100 - lo], [hi - s['mean'] * 100]], fmt='o',
                    ms=7, color=ARM[k], ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
        ax.annotate(f"{s['mean'] * 100:.1f}", (x + 0.2, s['mean'] * 100), xytext=(4, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
        if k in ref:
            ax.scatter([x - 0.16], [ref[k]], marker='D', s=30, facecolors='none', edgecolors=INK2, zorder=3)
            ax.annotate(f'原论文 {ref[k]}', (x - 0.16, ref[k]), xytext=(-6, 0), textcoords='offset points',
                        ha='right', va='center', color=INK2, fontsize=8.5)
    ax.set_xticks(range(3), ['ER\n随机回放', 'ER-C\n候选前向 + 随机 10 个', 'MIR\n作者实现'])
    ax.set_xlim(-0.8, 2.55)
    ax.set_ylabel('流末平均准确率（%）')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    d = e['diff']
    txt = (f"MIR − ER  {d['MIR-ER']['mean'] * 100:+.2f}  [{d['MIR-ER']['t95'][0] * 100:.2f}, "
           f"{d['MIR-ER']['t95'][1] * 100:.2f}]\n"
           f"ER-C − ER  {d['ER-C-ER']['mean'] * 100:+.2f}  [{d['ER-C-ER']['t95'][0] * 100:.2f}, "
           f"{d['ER-C-ER']['t95'][1] * 100:.2f}]\n"
           f"MIR − ER-C  {d['MIR-ER-C']['mean'] * 100:+.2f}  [{d['MIR-ER-C']['t95'][0] * 100:.2f}, "
           f"{d['MIR-ER-C']['t95'][1] * 100:.2f}]")
    ax.text(0.01, 0.99, '按流配对差（百分点，95% t 区间）\n' + txt, transform=ax.transAxes, va='top', ha='left',
            fontsize=8.5, color=INK, linespacing=1.4)
    ds, kind = NAME.get(spec, (spec, '流'))
    ax.set_title(f'{ds}：{n} 条{kind}的流末平均准确率', color=INK, fontsize=11, loc='left')
    ax.text(0, -0.2, f'细灰线连接同一条流；实心点为均值与 95% t 区间；空心菱形为{ref_label}。',
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


ROWS = (('main:own-swap', '自身 − 互换（主比较）'), ('main:own-public', '自身 − 公开规则'),
        ('main:own-random', '自身 − 随机'), ('main:swap-random', '互换 − 随机'),
        ('main:public-random', '公开规则 − 随机'), ('delta_sep', '自身分选 − 最佳共同批次'))


def fig_forks(a: dict, out: Path):
    f = a['forks']['summary']
    tau = a['tau'] * 100
    spec = a.get('spec', 'c10')
    ds, kind = NAME.get(spec, (spec, '流'))
    vc = a['forks']['variance_components_own_swap']['design']
    win = '窗口末：决策后 10 次更新' if spec != 'mini' else '窗口末：决策批之后 10 个新小批（32 次更新）'
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.25, 1]))
    panels = [(axes[0], '', win, ROWS)]
    if spec != 'mini':
        panels.append((axes[1], 'immediate_', '决策步后立即（无窗口）', ROWS[:5]))
    ys_all = np.arange(len(ROWS))[::-1]          # the same row positions in both panels
    for ax, pre, title, rows in panels:
        ax.set_facecolor(SURF)
        ys = ys_all[:len(rows)]
        if spec == 'mini':
            ax.axvline(tau, color=INK2, ls=':', lw=1)
            ax.text(tau, -0.62, f'正收益门槛 +{tau:.1f}', ha='center', fontsize=8, color=INK2)
        elif not pre:
            ax.axvspan(-tau, tau, color='#efeeea', zorder=0)
            ax.text(tau - 0.03, -0.62, f'实用门槛 ±{tau:.1f}', ha='right', va='bottom', fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        for y, (k, label) in zip(ys, rows):
            key = k if not pre else f'{pre}{k}'
            s = f[key]
            m, (lo, hi) = s['mean'] * 100, (np.array(s['boot95']) * 100)
            mk = 'D' if k == 'delta_sep' else 'o'
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mk, ms=6, color=ARM['ER'], ecolor=ARM['ER'],
                        elinewidth=1.6, capsize=3, zorder=3)
            ax.annotate(f'{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]', (hi, y), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=8, color=INK, zorder=4,
                        bbox=dict(boxstyle='square,pad=0.15', facecolor=SURF, edgecolor='none'))
        ax.set_yticks(ys_all, [lab for _, lab in ROWS] if not pre else [''] * len(ROWS))
        ax.set_ylim(-0.7, len(ROWS) - 0.3)
        ax.set_xlabel(f"主分数之差（百分点，{vc['streams']} 条流，95% 重抽区间）")
        ax.set_title(title, color=INK, fontsize=10.5, loc='left')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
    lo0 = min(f[k]['boot95'][0] for k, _ in ROWS) * 100
    hi0 = max(f[k]['boot95'][1] for k, _ in ROWS) * 100
    axes[0].set_xlim(min(lo0, -tau) - 0.25, max(hi0, tau) + 1.1)
    if spec == 'mini':
        ax = axes[1]
        ax.set_facecolor(SURF)
        ax.axhline(0, color=INK2, lw=0.8)
        for part, label, color in (('old', '旧类', ARM['ER']), ('cur', '当前类', ARM['ER-C']),
                                   ('main', '等权平均', INK)):
            values = [f[f'{prefix}{part}:own-swap'] for prefix in ('immediate_', 'after10_', '')]
            means = np.array([v['mean'] for v in values]) * 100
            lo, hi = np.array([v['boot95'] for v in values]).T * 100
            ax.plot([0, 10, 32], means, marker='o', color=color, label=label)
            ax.vlines([0, 10, 32], lo, hi, color=color)
        ax.set_xticks([0, 10, 32], ['0', '10', '32（主终点）'])
        ax.set_xlabel('决策后的 SGD 次数')
        ax.set_ylabel('准确率差（百分点，95% 重抽区间）')
        ax.set_title('自身与互换排名的配对差', loc='left', fontsize=10.5)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.legend(frameon=False)
    else:
        lo1 = min(f[f'immediate_{k}']['boot95'][0] for k, _ in ROWS[:5]) * 100
        hi1 = max(f[f'immediate_{k}']['boot95'][1] for k, _ in ROWS[:5]) * 100
        axes[1].set_xlim(lo1 - 0.4, hi1 + 2.6)
    fig.suptitle(f"同历史孪生的四种回放批（{ds} {kind}，每流 {vc['checkpoints']} 个检查点 × 2 状态 × {vc['futures']} 份未来）",
                 x=0.01, ha='left',
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    a = json.loads((run / 'analysis.json').read_text(encoding='utf-8'))
    setup()
    fig_eligibility(a, run / 'fig_eligibility.png')
    fig_forks(a, run / 'fig_forks.png')
    print('wrote', run / 'fig_eligibility.png', run / 'fig_forks.png')


if __name__ == '__main__':
    main()
