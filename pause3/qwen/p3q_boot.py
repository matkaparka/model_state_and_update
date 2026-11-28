"""E1 余量的前缀 × 题组两级自助（qwen/PLAN.md §3.3 末项；笔记本 CPU，只读主机返回的逐题正误位）。

  python p3q_boot.py runs/e1_dev [--n 2000]

每次重采样：前缀有放回抽样；四个评估面板（BoolQ/WiC × q/d）各自按题组（BoolQ 段落簇、WiC 目标词簇）有放回抽样，
得到每题权重，重算每条续程的 q（两类召回率平均）、d（预热末答对者中被改错的比例）与 J_T，再算逐前缀的点估计余量与
交叉评分可选收益并取平均。另报只重采样题组（前缀固定）的区间，对应设计所说“对新段落簇、新目标词的波动”。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mlp'))
import p3m_e1 as E  # noqa: E402

LAM, P = 0.001, 0.5


def bits(hexstr: str, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hexstr), np.uint8))[:n].astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=17)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
    fams = sorted([json.loads(x) for x in (run / 'families.jsonl').read_text(encoding='utf-8').splitlines()
                   if x.strip()], key=lambda r: r['fid'])
    panels = {}
    for task, nm in (('boolq', 'A'), ('wic', 'B')):
        for half in ('q', 'd'):
            items = meta['panels'][task][half]
            groups = sorted({x[1] for x in items})
            gi = {g: i for i, g in enumerate(groups)}
            panels[(nm, half)] = dict(g=np.array([gi[x[1]] for x in items]), y=np.array([x[2] for x in items]),
                                      ng=len(groups), n=len(items))
    nf = len(fams)
    nk = max(r['k'] for r in fams[0]['rows']) + 1
    # 逐行正误位
    C = {key: np.zeros((nf, 2, 3, nk, panels[key]['n']), bool) for key in panels}
    den = {nm: np.zeros((nf, panels[(nm, 'd')]['n']), bool) for nm in ('A', 'B')}
    cost = np.zeros((nf, 2, 3, nk))
    for i, fm in enumerate(fams):
        for nm in ('A', 'B'):
            den[nm][i] = bits(fm['warm_den_bits'][nm], panels[(nm, 'd')]['n'])
        for r in fm['rows']:
            for nm in ('A', 'B'):
                for half in ('q', 'd'):
                    C[(nm, half)][i, r['s'], r['a'], r['k']] = bits(r[f'c{half}_{nm}'], panels[(nm, half)]['n'])
            cost[i, r['s'], r['a'], r['k']] = r['cost_units']

    def G_from(w: dict, fam_idx=None) -> np.ndarray:
        idx = np.arange(nf) if fam_idx is None else fam_idx
        J = -LAM * cost[idx]
        for nm, pw in (('A', P), ('B', 1 - P)):
            pq = panels[(nm, 'q')]
            wq = w[(nm, 'q')]
            c = C[(nm, 'q')][idx]
            pos, neg = pq['y'] == 1, pq['y'] == 0
            rec_p = (c[..., pos] * wq[pos]).sum(-1) / max(wq[pos].sum(), 1e-12)
            rec_n = (c[..., neg] * wq[neg]).sum(-1) / max(wq[neg].sum(), 1e-12)
            J = J + pw * 0.5 * (rec_p + rec_n)
            wd = w[(nm, 'd')]
            dm = den[nm][idx][:, None, None, None, :]
            cd = C[(nm, 'd')][idx]
            num = ((dm & ~cd) * wd).sum(-1)
            dd = (dm * wd).sum(-1)
            J = J - 0.5 * num / np.maximum(dd, 1e-12)
        return J                                                   # (prefix, s, a, k)

    def stats_of(G: np.ndarray):
        fams_like = []
        for i in range(G.shape[0]):
            rows = [dict(fid=i, k=k, s=s, a=act, G={str(LAM): float(G[i, s, act, k])})
                    for s in range(2) for act in range(3) for k in range(nk)]
            fams_like.append(dict(fid=i, rows=rows, match_scores=[[0, 0], [0, 0]], twin_param_l2=0.0, readout_l2=0.0))
        res = E.analyze(fams_like, LAM, n_boot=10)
        s = res['summary']
        return s['plug_in_mean'], s['crossfit_selectable_mean'], s['upper_mean']

    ones = {key: np.ones(p['n']) for key, p in panels.items()}
    base = stats_of(G_from(ones))
    g = np.random.default_rng(a.seed)
    both, items_only = [], []
    for _ in range(a.n):
        w = {}
        for key, p in panels.items():
            cnt = np.bincount(g.integers(0, p['ng'], p['ng']), minlength=p['ng'])
            w[key] = cnt[p['g']].astype(float)
        items_only.append(stats_of(G_from(w)))
        pf = g.integers(0, nf, nf)
        both.append(stats_of(G_from(w, pf)))
    both, items_only = np.array(both), np.array(items_only)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
    out = dict(n_boot=a.n, point=dict(plug_in=base[0], crossfit=base[1], upper_mean=base[2]),
               prefix_and_groups=dict(plug_in=q(both[:, 0]), crossfit=q(both[:, 1]), upper_mean=q(both[:, 2])),
               groups_only=dict(plug_in=q(items_only[:, 0]), crossfit=q(items_only[:, 1]),
                                upper_mean=q(items_only[:, 2])),
               panel_groups={f'{k[0]}_{k[1]}': dict(items=p['n'], groups=p['ng']) for k, p in panels.items()})
    (run / 'bootstrap_groups.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
