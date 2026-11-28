"""E1 停止判据盲测：评分与作图（PLAN.md 第 7–8 节）。

  python bt_score.py RUN_DIR

全部判定写完后才运行，这是真值与判定第一次放在一起。逐轮核对样本散列与分析进程的盲法标记，写 results.json、
tables.md 与图。
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

DELTA = 0.01
Z95 = 1.959963984540054
FREQS = (0.8, 0.3, 0.1)
TARGETS = (0.0025, 0.005, 0.0075, 0.010, 0.012, 0.015, 0.020)
SCALE_NAME = dict(mlp='MLP：64 个家族 × 16 份未来', qwen='Qwen 限容量：8 个前缀 × 4 份未来',
                  qwen32='Qwen 限容量：32 个前缀 × 4 份未来')
SCALE_ORDER = ('mlp', 'qwen', 'qwen32')


def scales_of(res: dict) -> list[str]:
    return [s for s in SCALE_ORDER if s in res['scales']]
DESIGN_NAME = dict(sym='主设计：对称反转', main='次设计：保留 A、B 主效应')
FREQ_NAME = {0.8: '80% 前缀小幅反转', 0.3: '30% 前缀中等反转', 0.1: '10% 前缀大幅反转'}

# 参考配色（dataviz 技能 palette.md，浅色；前三个分类色经校验三色两两通过）
SURF, INK1, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SERIES = {0.8: ('#2a78d6', 'o'), 0.3: ('#eb6834', 's'), 0.1: ('#1baf7a', '^')}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / den
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)          # 端点处按精确值取 0、1，避免浮点舍入
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def prop(flags) -> dict:
    flags = [bool(x) for x in flags]
    k, n = sum(flags), len(flags)
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, p=k / n if n else float('nan'), lo=lo, hi=hi)


def read_gz_json(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        return json.load(g)


def load(run: Path):
    truth = read_gz_json(run / 'truth.json.gz')
    reps = read_gz_json(run / 'truth_reps.json.gz')
    verd, dup = {}, 0
    with gzip.open(run / 'verdicts.jsonl.gz', 'rt', encoding='utf-8') as g:
        for line in g:
            r = json.loads(line)
            key = (r['code'], r['rep'])
            dup += key in verd
            verd[key] = r
    meta = json.loads((run / 'verdict_meta.json').read_text(encoding='utf-8'))
    return truth, reps, verd, meta, dup


def region(target: float) -> str:
    return 'null' if target == 0 else ('below' if target < DELTA else ('boundary' if target == DELTA else 'above'))


def score(run: Path) -> dict:
    truth, reps, verd, meta, dup = load(run)
    missing = mismatch = 0
    out = []
    for c in truth['conditions']:
        code, scale = c['code'], c['scale']
        n_pref = truth['scales'][scale]['n_prefix']
        V = []
        for rep, sha, n_rev, m_s in reps[code]:
            v = verd.get((code, rep))
            if v is None:
                missing += 1
                continue
            mismatch += v['sha'] != sha
            V.append((v, n_rev, m_s))
        M = c['mean_margin']
        upper = np.array([v['UB'] if scale == 'mlp' else v['UB_upper95'] for v, _, _ in V])
        stop = [v['verdict'] == 'STOP' for v, _, _ in V]
        miss = [nr == 0 for _, nr, _ in V]
        row = dict(code=code, scale=scale, design=c['design'], f=c['f'], target=c['target'], region=region(c['target']),
                   mean_margin=M, mean_bound=c['mean_bound'], m_per_reversed=c['m'], reps=len(V),
                   stop=prop(stop), cover=prop(upper >= M),
                   upper_mean=float(upper.mean()), upper_median=float(np.median(upper)),
                   sample_margin_mean=float(np.mean([m for _, _, m in V])),
                   miss=prop(miss), miss_theory=(1 - c['f']) ** n_pref,
                   stop_given_miss=prop([s for s, m in zip(stop, miss) if m]),
                   stop_given_hit=prop([s for s, m in zip(stop, miss) if not m]))
        if scale == 'mlp':
            row.update(pass_=prop([v['verdict'] == 'PASS' for v, _, _ in V]),
                       undecided=prop([v['verdict'] == 'UNDECIDED' for v, _, _ in V]),
                       lb_above=prop([v['LB'] > DELTA for v, _, _ in V]),
                       confirmed_any=prop([v['confirmed'] > 0 for v, _, _ in V]))
        else:
            row.update(cont=prop([v['decision'] == 'CONTINUE' for v, _, _ in V]),
                       go_e2=prop([v['verdict'] == 'GO_E2' for v, _, _ in V]),
                       undecided=prop([v['verdict'] == 'UNDECIDED' for v, _, _ in V]),
                       verified_any=prop([v['verified'] > 0 for v, _, _ in V]))
        row['coverage_good'] = row['cover']['hi'] >= 0.95
        row['frequent_false_stop'] = row['region'] == 'above' and row['stop']['lo'] > 0.05
        out.append(row)
    readings = {}
    for scale in [s for s in SCALE_ORDER if s in truth['scales']]:
        rows = [r for r in out if r['scale'] == scale]
        readings[scale] = dict(
            coverage_good_all=all(r['coverage_good'] for r in rows),
            coverage_short=[(r['design'], r['f'], r['target'], round(r['cover']['p'], 4)) for r in rows
                            if not r['coverage_good']],
            frequent_false_stop=[(r['design'], r['f'], r['target'], round(r['stop']['p'], 4)) for r in rows
                                 if r['frequent_false_stop']])
    checks = dict(verdicts=len(verd), expected=sum(len(v) for v in reps.values()), duplicates=dup, missing=missing,
                  sha_mismatch=int(mismatch), all_workers_blind=meta['all_workers_blind'],
                  plan_sha16=truth['plan_sha16'], smoke=truth['smoke'])
    return dict(checks=checks, readings=readings, conditions=out, scales=truth['scales'])


# ---- 表与图 --------------------------------------------------------------------------------------------------------
def find(rows, scale, design, f, target):
    for r in rows:
        if r['scale'] == scale and r['design'] == design and r['f'] == f and r['target'] == target:
            return r
    raise KeyError((scale, design, f, target))


def pct(x: dict) -> str:
    return f"{100 * x['p']:.1f}% [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"


def tables_md(res: dict) -> str:
    rows = res['conditions']
    L = ['# 盲测结果表（bt_score.py 自动生成）', '',
         '比例后的方括号为 Wilson 95% 蒙特卡洛区间，每格 2,000 轮。', '']
    for design in ('sym', 'main'):
        for scale in scales_of(res):
            null = find(rows, scale, 'null', 0.0, 0.0)
            L += [f'## {DESIGN_NAME[design]}｜{SCALE_NAME[scale]}', '',
                  '| 真实平均余量 | 反转频率 | 判停率 | 上限覆盖率 | ' +
                  ('PASS | UNDECIDED |' if scale == 'mlp' else '继续取样 | 其中 GO_E2 |') +
                  ' 漏抽率（理论） | 漏抽时判停 | 未漏抽时判停 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']

            def line(r, label):
                a = (pct(r['pass_']), pct(r['undecided'])) if scale == 'mlp' else (pct(r['cont']), pct(r['go_e2']))
                hit = pct(r['stop_given_hit']) if r['stop_given_hit']['n'] else '—'
                miss = (f"{pct(r['stop_given_miss'])}（{r['stop_given_miss']['n']} 轮）"
                        if r['stop_given_miss']['n'] else '—')
                return (f"| {r['target']:g} | {label} | {pct(r['stop'])} | {pct(r['cover'])} | {a[0]} | {a[1]} | "
                        f"{100 * r['miss']['p']:.1f}%（{100 * r['miss_theory']:.1f}%） | {miss} | {hit} |")
            L.append(line(null, '零收益对照'))
            for t in TARGETS:
                for f in FREQS:
                    L.append(line(find(rows, scale, design, f, t), f'{f:g}'))
            L.append('')
    L += ['## 读法（PLAN §8）', '']
    for scale in scales_of(res):
        r = res['readings'][scale]
        L.append(f"- {SCALE_NAME[scale]}：全部条件覆盖良好 = {r['coverage_good_all']}；覆盖不足的条件 "
                 f"{r['coverage_short'] or '无'}；频繁误停的条件 {r['frequent_false_stop'] or '无'}。")
    L.append('')
    return '\n'.join(L)


def setup_fonts():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams['axes.unicode_minus'] = False


def figure(res: dict, design: str, metric: str, path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    setup_fonts()
    rows = res['conditions']
    scales = scales_of(res)
    fig, axes = plt.subplots(1, len(scales), figsize=(5.2 * len(scales), 4.4), sharey=True, facecolor=SURF,
                             squeeze=False)
    axes = axes[0]
    for ax, scale in zip(axes, scales):
        ax.set_facecolor(SURF)
        null = find(rows, scale, 'null', 0.0, 0.0)
        n_pref = res['scales'][scale]['n_prefix']
        for f in FREQS:
            pts = [null] + [find(rows, scale, design, f, t) for t in TARGETS]
            x = np.array([0.0] + list(TARGETS))
            y = np.array([p[metric]['p'] for p in pts])
            lo = np.array([p[metric]['lo'] for p in pts])
            hi = np.array([p[metric]['hi'] for p in pts])
            col, mk = SERIES[f]
            ax.plot(x, y, color=col, lw=2, solid_capstyle='round', solid_joinstyle='round', zorder=3,
                    label=FREQ_NAME[f])
            ax.vlines(x, lo, hi, color=col, lw=1, zorder=2)
            ax.scatter(x[1:], y[1:], s=42, marker=mk, color=col, edgecolors=SURF, linewidths=1.5, zorder=4)
            if metric == 'stop':
                miss = (1 - f) ** n_pref
                if miss >= 0.01:
                    sup = str(n_pref).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))
                    ax.hlines(miss, TARGETS[0], TARGETS[-1], color=col, lw=1, linestyles=(0, (1, 2)), zorder=1)
                    ax.text(TARGETS[-1], miss + 0.025, f'漏抽概率 {1 - f:g}{sup} = {miss:.2f}', color=INK2,
                            fontsize=8.5, ha='right', va='bottom')
        ax.scatter([0.0], [null[metric]['p']], s=42, marker='D', color=MUTED, edgecolors=SURF, linewidths=1.5,
                   zorder=5, label='零收益对照')
        ax.axvline(DELTA, color=AXIS, lw=1, zorder=1)
        ax.text(DELTA, 1.02 if metric == 'stop' else 0.505, ' δ = 0.01', color=INK2, fontsize=8.5, ha='left',
                va='bottom')
        if metric == 'cover':
            ax.axhline(0.95, color=AXIS, lw=1, zorder=1)
        ax.set_title(SCALE_NAME[scale], color=INK1, fontsize=10.5, loc='left')
        ax.set_xlim(-0.0008, 0.0208)
        if metric == 'stop':
            ax.set_ylim(-0.02, 1.08)
        else:
            ax.set_ylim(0.49, 1.03)
            ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xticks([0, 0.005, 0.01, 0.015, 0.02])
        ax.set_xticklabels(['0', '0.005', '0.010', '0.015', '0.020'])
        ax.set_xlabel('真实平均余量（净效用单位）', color=INK2, fontsize=9.5)
        ax.grid(axis='y', color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, length=0)
    axes[0].set_ylabel('判停率' if metric == 'stop' else '单侧 95% 上限覆盖真值的比例（横线为 0.95）', color=INK2,
                       fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.text(0.012, 0.975, DESIGN_NAME[design], ha='left', va='center', color=INK1, fontsize=10)
    fig.legend(handles, labels, loc='center', ncol=4, frameon=False, fontsize=9, labelcolor=INK2,
               bbox_to_anchor=(0.56, 0.975))
    fig.subplots_adjust(left=0.07 if len(scales) == 2 else 0.05, right=0.985, bottom=0.13, top=0.85, wspace=0.07)
    fig.savefig(path, dpi=200, facecolor=SURF)
    plt.close(fig)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def combined(runs: list[Path]) -> dict:
    """把几次运行的 results.json 合成一份，只用于并列作图。"""
    out = dict(conditions=[], scales={})
    for r in runs:
        x = json.loads((r / 'results.json').read_text(encoding='utf-8'))
        out['conditions'] += x['conditions']
        out['scales'].update(x['scales'])
    return out


def main(argv=None):
    args = list(argv or sys.argv[1:])
    run = Path(args[0])
    res = score(run)
    (run / 'results.json').write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False) + '\n',
                                      encoding='utf-8', newline='\n')
    (run / 'tables.md').write_text(tables_md(res), encoding='utf-8', newline='\n')
    for design in ('sym', 'main'):
        figure(res, design, 'stop', run / f'fig_stop_{design}.png')
        figure(res, design, 'cover', run / f'fig_cover_{design}.png')
    if len(args) > 1:                                  # bt_score.py RUN_DIR OTHER_RUN ...：并列主图
        both = combined([Path(x) for x in args[1:]] + [run])
        for design in ('sym', 'main'):
            figure(both, design, 'stop', run / f'fig_stop_{design}_combined.png')
    print(json.dumps(jsonable(dict(checks=res['checks'], readings=res['readings'])), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
