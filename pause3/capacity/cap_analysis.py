"""限容量知识写入：首批开发的分析（RUN_PLAN.md 第 5 节），只用 CPU。

  python cap_analysis.py analyze RUN_DIR [--boot 10000]

读 RUN_DIR/prefix_*.json.gz，写 RUN_DIR/analysis.json。统计量先在前缀内配对算好，再只对整前缀有放回重抽。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cap_data import read_gz  # noqa: E402

ACTIONS = ('KEEP', 'A', 'B')
COST = dict(KEEP=1, A=2, B=2)          # standard 8-fact batches written by the action and the fixed continuation
GAIN, DAMAGE, DELTA = 0.02, 0.05, 0.01
WEIGHTS = (0.0, 0.001, 0.002)


# ---- per prefix ----------------------------------------------------------------------------------------------------------
def fact_acc(items, ok: str) -> tuple[dict, list]:
    """items: the record's fact questions; ok holds one bit per fact question followed by one bit per protection
    question (run_eval appends the protection questions after the facts)."""
    if len(ok) < len(items):
        raise ValueError('fewer answers than fact questions')
    per = {}
    for (u, kind, _), b in zip(items, ok):
        per.setdefault(u, []).append(b == '1')
    prot = [b == '1' for b in ok[len(items):]]
    return {u: sum(v) / len(v) for u, v in per.items()}, prot


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def prefix_stats(rec: dict, weight: float = 0.001) -> dict:
    pre, first, futs = rec['preload'], rec['first'], rec['futures']
    offered1 = first['A'] + first['B']
    n_fut = len(futs)
    G = np.zeros((2, 3, n_fut))
    comp = {}
    imm = {}
    retention = {}
    for s in (0, 1):
        st = rec['states'][str(s)]
        for ai, a in enumerate(ACTIONS):
            br = st['branches'][a]
            acc_i, prot_i = fact_acc(rec['items']['immediate'], br['immediate']['ok'])
            imm[(s, a)] = dict(acc=acc_i, d=1 - mean(prot_i) if prot_i else 0.0)
            evicted = [p[3] for p in br['plan'] if p[3]]
            for j, fu in enumerate(br['futures']):
                acc, prot = fact_acc(rec['items']['end'][j], fu['end']['ok'])
                q_old = mean(acc[u] for u in pre)
                q_offer = mean(acc[u] for u in offered1 + futs[j]['drawn'])
                d_base = 1 - mean(prot) if prot else 0.0
                U = 0.5 * q_old + 0.5 * q_offer - d_base
                G[s, ai, j] = U - weight * COST[a]
                comp[(s, a, j)] = dict(q_old=q_old, q_offer=q_offer, d_base=d_base, U=U)
                if evicted:
                    retention.setdefault(a, []).append(mean(acc[u] for u in evicted))
    gains = []
    for s in (0, 1):
        k = imm[(s, 'KEEP')]['acc']
        gA = mean(imm[(s, 'A')]['acc'][u] - k[u] for u in first['A'])
        gB = mean(imm[(s, 'B')]['acc'][u] - k[u] for u in first['B'])
        gains.append((gA + gB) / 2)
    d_fixed = {a: mean(comp[(s, a, j)]['d_base'] for s in (0, 1) for j in range(n_fut)) for a in ACTIONS}
    pre_acc = [mean(imm[(s, 'KEEP')]['acc'][u] for u in pre) for s in (0, 1)]
    return dict(G=G, comp=comp, gain=mean(gains), gains_by_state=gains, d_fixed=d_fixed, pre_acc=pre_acc,
                retention={a: mean(v) for a, v in retention.items()},
                imm_acc={f'{s}{a}': dict(own_A=mean(imm[(s, a)]['acc'][u] for u in first['A']),
                                         own_B=mean(imm[(s, a)]['acc'][u] for u in first['B']),
                                         old=mean(imm[(s, a)]['acc'][u] for u in pre), d=imm[(s, a)]['d'])
                         for s in (0, 1) for a in ACTIONS})


def e1(G: np.ndarray, halves=None) -> dict:
    """PLAN §5 on one prefix: G[s, a, j] (2 states x 3 actions x futures); halves: discovery/scoring futures
    (default: the first and the second half of the futures, then swapped)."""
    if halves is None:
        n = G.shape[2]
        halves = (tuple(range(n // 2)), tuple(range(n // 2, n)))
    mu = G.mean(axis=2)
    common = mu.mean(axis=0)
    m_hat = (mu[0].max() + mu[1].max()) / 2 - common.max()
    d = mu[0] - mu[1]
    ub = (d.max() - d.min()) / 4
    lbs, picks, verified, unsettled = [], [], False, False
    for D, S in (halves, halves[::-1]):
        mD = G[:, :, list(D)].mean(axis=2)
        mS = G[:, :, list(S)].mean(axis=2)
        a0, a1 = int(np.argmax(mD[0])), int(np.argmax(mD[1]))     # ties: the first in KEEP, A, B order
        lbs.append((mS[0, a0] + mS[1, a1]) / 2 - mS.mean(axis=0).max())
        picks.append((ACTIONS[a0], ACTIONS[a1]))
        if a0 != a1:
            ok = all(min(G[s, a, j] - G[s, b, j] for j in S) > 0
                     for s, a in ((0, a0), (1, a1)) for b in range(3) if b != a)
            if ok:
                verified = True
            else:
                unsettled = True
    return dict(mu=mu.tolist(), M_hat=float(m_hat), UB=float(ub), LB=float(np.mean(lbs)), LB_halves=[float(x) for x in lbs],
                d=d.tolist(), picks=picks, verified_reversal=verified, unsettled=unsettled and not verified,
                best_common=ACTIONS[int(np.argmax(common))])


# ---- intervals ---------------------------------------------------------------------------------------------------------------
def boot_means(X: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    """X: prefixes x statistics. Means over resampled prefixes, n_boot x statistics."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, X.shape[0], size=(n_boot, X.shape[0]))
    return X[idx].mean(axis=1)


def simultaneous(X: np.ndarray, n_boot: int, level: float = 0.95, seed: int = 0):
    """Max-|t| simultaneous intervals for the column means of X (prefix-cluster bootstrap)."""
    m = X.mean(axis=0)
    B = boot_means(X, n_boot, seed)
    se = B.std(axis=0, ddof=1)
    safe = np.where(se > 0, se, np.inf)
    t = np.abs((B - m) / safe).max(axis=1)
    c = float(np.quantile(t, level))
    return m, m - c * se, m + c * se, c, se


def verdict_ge(lo, hi, thr):
    return 'PASS' if lo >= thr else ('FAIL' if hi < thr else 'UNDECIDED')


def verdict_le(lo, hi, thr):
    return 'PASS' if hi <= thr else ('FAIL' if lo > thr else 'UNDECIDED')


# ---- analysis -------------------------------------------------------------------------------------------------------------------
def load(run: Path) -> dict:
    return {p.name[len('prefix_'):-len('.json.gz')]: read_gz(p) for p in sorted(Path(run).glob('prefix_*.json.gz'))}


def analyze(recs: dict, n_boot: int = 10000) -> dict:
    names = sorted(recs)
    per = {w: {n: prefix_stats(recs[n], w) for n in names} for w in WEIGHTS}
    st = per[0.001]
    # eligibility
    X = np.array([[st[n]['gain'], st[n]['d_fixed']['A'], st[n]['d_fixed']['B']] for n in names])
    m, lo, hi, c, se = simultaneous(X, n_boot)
    v_gain = verdict_ge(lo[0], hi[0], GAIN)
    v_dA, v_dB = verdict_le(lo[1], hi[1], DAMAGE), verdict_le(lo[2], hi[2], DAMAGE)
    if v_gain == 'PASS' and 'PASS' in (v_dA, v_dB):
        elig = 'PASS'
    elif v_gain == 'FAIL' or (v_dA == 'FAIL' and v_dB == 'FAIL'):
        elig = 'FAIL'
    else:
        elig = 'UNDECIDED'
    eligibility = dict(verdict=elig, critical=c, immediate_gain=dict(est=m[0], lo=lo[0], hi=hi[0], verdict=v_gain),
                       d_base_fixed_A=dict(est=m[1], lo=lo[1], hi=hi[1], verdict=v_dA),
                       d_base_fixed_B=dict(est=m[2], lo=lo[2], hi=hi[2], verdict=v_dB))
    # E1 at each discount
    e1s = {}
    for w in WEIGHTS:
        rows = {n: e1(per[w][n]['G']) for n in names}
        L = np.array([[rows[n]['LB'], rows[n]['UB'], rows[n]['M_hat']] for n in names])
        B = boot_means(L, n_boot, seed=1)
        lb_lo, ub_hi = float(np.quantile(B[:, 0], 0.05)), float(np.quantile(B[:, 1], 0.95))
        if ub_hi < DELTA:
            v = 'STOP'
        elif lb_lo > DELTA:
            v = 'GO_E2'
        else:
            v = 'UNDECIDED'
        e1s[str(w)] = dict(per_prefix=rows, LB=float(L[:, 0].mean()), LB_lower95=lb_lo, UB=float(L[:, 1].mean()),
                           UB_upper95=ub_hi, M_hat=float(L[:, 2].mean()), verdict=v,
                           verified_reversals=sum(r['verified_reversal'] for r in rows.values()),
                           unsettled=sum(r['unsettled'] for r in rows.values()),
                           best_common={a: sum(r['best_common'] == a for r in rows.values()) for a in ACTIONS})
    # descriptives
    def avg(key):
        return {a: float(np.mean([np.mean([st[n]['comp'][(s, a, j)][key] for s in (0, 1)
                                           for j in range(len(recs[n]['futures']))]) for n in names])) for a in ACTIONS}
    pre_diff = {n: st[n]['pre_acc'][0] - st[n]['pre_acc'][1] for n in names}
    small = [n for n in names if abs(pre_diff[n]) <= 0.01]
    desc = dict(
        q_old=avg('q_old'), q_offer=avg('q_offer'), d_base=avg('d_base'), U=avg('U'),
        retention_of_evicted={a: float(np.mean([st[n]['retention'][a] for n in names])) for a in ('A', 'B')},
        immediate={k: {f: float(np.mean([st[n]['imm_acc'][k][f] for n in names])) for f in ('own_A', 'own_B', 'old', 'd')}
                   for k in st[names[0]]['imm_acc']},
        pre_write_accuracy={n: st[n]['pre_acc'] for n in names}, pre_write_diff=pre_diff,
        pre_write_small_diff=dict(prefixes=small, share=len(small) / len(names),
                                  UB_mean=float(np.mean([e1s['0.001']['per_prefix'][n]['UB'] for n in small]))
                                  if small else None),
        evict_overlap={n: recs[n]['evict_overlap'] for n in names},
        protection={n: dict(n=recs[n]['protection']['n'], checked=recs[n]['protection']['checked']) for n in names},
        twin_identical={n: recs[n]['twin']['identical'] for n in names},
        future_overlap={n: [len(set(recs[n]['futures'][0]['drawn']) & set(f['drawn'])) for f in recs[n]['futures']]
                        for n in names})
    # checks and costs
    checks = {n: recs[n]['checks'] for n in names}
    all_ok = all(c['empty_table_equals_base'] and c['public_history_identical']
                 and all(v['bytes_equal'] and v['rerun_identical'] for v in c['keep'].values())
                 and all(x['digest_equal'] and x['eval_identical'] for x in c['reload_reproduces_next_write'])
                 for c in checks.values())
    comp8 = [x[3] for n in names for x in recs[n]['clock']['compile'] if x[0] in ('event1', 'event2')]
    inst = [x[1] for n in names for x in recs[n]['clock']['install'] if x[0].startswith('event')]
    unit = float(np.mean(comp8) + np.mean(inst)) if comp8 else None
    evals = [x for n in names for x in recs[n]['clock']['eval']]
    costs = dict(
        unit_seconds_8_fact_compile_install=unit, compile_8_mean=float(np.mean(comp8)) if comp8 else None,
        compile_64_mean=float(np.mean([x[3] for n in names for x in recs[n]['clock']['compile'] if x[0] == 'preload'])),
        install_mean_ms=1000 * float(np.mean(inst)) if inst else None,
        snapshot_mean_ms=1000 * float(np.mean([x[1] for n in names for x in recs[n]['clock']['snapshot']])),
        reload_mean_ms=1000 * float(np.mean([x[1] for n in names for x in recs[n]['clock']['reload']])),
        readout_mean_seconds=float(np.mean([x[2] for n in names for x in recs[n]['clock']['readout']])),
        eval_seconds_per_question=float(sum(x[2] for x in evals) / max(1, sum(x[1] for x in evals))),
        screen_seconds=float(np.mean([recs[n]['clock']['screen'] for n in names])),
        prefix_seconds=float(np.mean([recs[n]['seconds'] for n in names])),
        tensor_bytes=recs[names[0]]['tensor_bytes'],
        snapshot_bytes=int(np.mean([x[2] for n in names for x in recs[n]['clock']['snapshot']])))
    return dict(prefixes=names, eligibility=eligibility, e1=e1s, descriptives=desc, checks_all_ok=all_ok,
                checks=checks, costs=costs, boot=n_boot)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('analyze',))
    ap.add_argument('run')
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args(argv)
    res = analyze(load(Path(a.run)), a.boot)
    (Path(a.run) / 'analysis.json').write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False) + '\n',
                                               encoding='utf-8', newline='\n')
    e = res['e1']['0.001']
    print(json.dumps(jsonable(dict(eligibility=res['eligibility'], e1={k: e[k] for k in
                                   ('LB', 'LB_lower95', 'UB', 'UB_upper95', 'M_hat', 'verdict', 'verified_reversals',
                                    'unsettled', 'best_common')}, checks_all_ok=res['checks_all_ok'],
                                   costs=res['costs'])), indent=1))


if __name__ == '__main__':
    main()
