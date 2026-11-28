"""汇总 MLP 先导的验收、E1、收尾规则与诊断结果，写 runs/report_numbers.json（报告中的数字都取自这里）。

  python p3m_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = HERE / 'runs'


def load_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]


def boot_ci(x, n=20000, seed=3):
    x = np.asarray(x, float)
    g = np.random.default_rng(seed)
    b = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def rules(run: str):
    fams = load_jsonl(RUNS / run / 'families.jsonl')
    lr = next(iter(fams[0]['by_lr']))
    pols = list(fams[0]['by_lr'][lr]['streams'])
    J = {p: np.array([np.mean([s['J']['0.001'] for s in fm['by_lr'][lr]['streams'][p]]) for fm in fams]) for p in pols}
    comp = {p: dict(q_A=float(np.mean([np.mean([s['q_A'] for s in fm['by_lr'][lr]['streams'][p]]) for fm in fams])),
                    q_B=float(np.mean([np.mean([s['q_B'] for s in fm['by_lr'][lr]['streams'][p]]) for fm in fams])),
                    d_A=float(np.mean([np.mean([s['d_A'] for s in fm['by_lr'][lr]['streams'][p]]) for fm in fams])),
                    d_B=float(np.mean([np.mean([s['d_B'] for s in fm['by_lr'][lr]['streams'][p]]) for fm in fams])))
            for p in pols}
    out = {}
    for p in pols:
        d = J[p] - J['alt']
        out[p] = dict(J=float(J[p].mean()), vs_alt=float(d.mean()), vs_alt_boot95=boot_ci(d), **comp[p])
    best = max(pols, key=lambda p: J[p].mean())
    return dict(n_families=len(fams), lr=float(lr), rules=out, best=best)


def leverage(run: str):
    """第 8 步三个动作在流末 J_T 上的差距（每状态最大减最小，按未来平均后）与即时（第 8 步后）差距。"""
    fams = load_jsonl(RUNS / run / 'families.jsonl')
    end, imm, twin_gap = [], [], []
    for fm in fams:
        rows = fm['rows']
        nk = max(r['k'] for r in rows) + 1
        G = np.zeros((2, 3, nk))
        P = np.zeros((2, 3, nk))
        for r in rows:
            G[r['s'], r['a'], r['k']] = r['G']['0.001']
            P[r['s'], r['a'], r['k']] = fm['p'] * r['post8']['q_A'] + (1 - fm['p']) * r['post8']['q_B'] \
                - (r['post8']['d_A'] + r['post8']['d_B']) / 2
        mu, pm = G.mean(-1), P.mean(-1)
        end += list(mu.max(1) - mu.min(1))
        imm += list(pm.max(1) - pm.min(1))
        D = mu - mu[:, [2]]
        twin_gap.append(float(np.abs(D[0] - D[1]).max()))
    return dict(end_range_median=float(np.median(end)), end_range_p90=float(np.quantile(end, 0.9)),
                immediate_range_median=float(np.median(imm)),
                twin_action_gap_median=float(np.median(twin_gap)), twin_action_gap_max=float(np.max(twin_gap)))


def main():
    out = dict(plan_v1_sha16=(RUNS / 'plan_v1.sha').read_text().strip())
    for name in ('accept_dev', 'accept_dev_v1'):
        s = json.loads((RUNS / name / 'summary.json').read_text(encoding='utf-8'))
        out[name] = dict(selection=s.get('selection'),
                         by_lr={lr: dict(warm=v['warm_acc_warmdist'], criteria=v['criteria'],
                                         policies={p: {k: m[k] for k in ('q_A', 'q_B', 'd_A', 'd_B', 'J')}
                                                   for p, m in v['policies'].items()})
                                for lr, v in s['by_lr'].items()})
    for name in ('e1_dev', 'e1_confirm', 'e1_dev_v1', 'e1_confirm_v1', 'diag_pseudo_twins'):
        a = json.loads((RUNS / name / 'analysis.json').read_text(encoding='utf-8'))
        s = a['summary']['0.001']
        out[name] = dict(verdict=a['verdict'], size_rule=a['size_rule'],
                         lam_sensitivity={l: dict(UB=v['UB'], LB=v['LB'], plug_in=v['plug_in_mean'],
                                                  verdict=v['verdict']) for l, v in a['summary'].items()},
                         **{k: s[k] for k in ('n_families', 'n_futures', 'n_continuations', 'plug_in_mean',
                                              'plug_in_boot95', 'crossfit_selectable_mean',
                                              'crossfit_selectable_boot95', 'LB', 'UB', 'upper_mean',
                                              'reversal_rate', 'reversal_found_halves',
                                              'reversal_confirmed_halves', 'keep_best_rate', 'best_action_counts',
                                              'winner_margin_median', 'half_width_mean', 'sd_future_median',
                                              'twin_param_l2_median', 'readout_l2_median', 'matched_1pp_share',
                                              'matched_1pp_plug_in_mean')},
                         leverage=leverage(name))
    for name in ('rules_confirm', 'rules_confirm_v1'):
        out[name] = rules(name)
    (RUNS / 'report_numbers.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n',
                                              encoding='utf-8', newline='\n')
    for k in ('e1_dev', 'e1_confirm', 'e1_dev_v1', 'e1_confirm_v1', 'diag_pseudo_twins'):
        v = out[k]
        print(k, v['verdict'][:4], 'UB', round(v['UB'], 5), 'LB', round(v['LB'], 5), 'plug', round(v['plug_in_mean'], 6),
              'rev', v['reversal_rate'], v['reversal_confirmed_halves'], 'lev', v['leverage'])
    for k in ('rules_confirm', 'rules_confirm_v1'):
        print(k, out[k]['best'], {p: (round(r['J'], 4), round(r['vs_alt'], 4), [round(x, 4) for x in r['vs_alt_boot95']])
                                  for p, r in out[k]['rules'].items()})


if __name__ == '__main__':
    main()
