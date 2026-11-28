"""A2/A3 analysis (capacity/addon/PLAN_A23.md §2.2-2.3, §3), CPU only.

  python cap_a23_analysis.py RUNS/addon          writes RUNS/addon/a23_analysis.json

E1 uses the original cap_analysis.prefix_stats / e1 / boot_means; A3 runs the original cap_analysis.analyze unchanged.
E2 (A2-Targeted only): the PLAN.md §4 ridge rule with prefix two-fold cross-fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAP = HERE.parent
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(HERE))
import cap_analysis as A  # noqa: E402
from cap_data import read_gz  # noqa: E402
from so_data import h  # noqa: E402

CONDITIONS = ('disjoint', 'targeted')
ALPHAS = (0.1, 1.0, 10.0, 100.0)
GROUPS_A = ('candA', 'evictA', 'candB', 'evictB')
WEIGHT, N_BOOT = 0.001, 10000


def load_dir(d: Path) -> dict:
    return {p.name[len('prefix_'):-len('.json.gz')]: read_gz(p) for p in sorted(d.glob('prefix_*.json.gz'))}


def view(rec: dict, cond: str) -> dict:
    """The condition's states in the shape cap_analysis.prefix_stats reads."""
    return dict(rec, states=rec['conditions'][cond]['states'])


# ---- E1 ------------------------------------------------------------------------------------------------------------
def e1_summary(recs: dict, cond: str | None, weight: float = WEIGHT) -> dict:
    names = sorted(recs)
    stats = {n: A.prefix_stats(view(recs[n], cond) if cond else recs[n], weight) for n in names}
    rows = {n: A.e1(stats[n]['G']) for n in names}
    L = np.array([[rows[n]['LB'], rows[n]['UB'], rows[n]['M_hat']] for n in names])
    B = A.boot_means(L, N_BOOT, seed=1)
    lb_lo, ub_hi = float(np.quantile(B[:, 0], 0.05)), float(np.quantile(B[:, 1], 0.95))
    verdict = 'STOP' if ub_hi < A.DELTA else ('GO_E2' if lb_lo > A.DELTA else 'UNDECIDED')
    X = np.array([[stats[n]['gain'], stats[n]['d_fixed']['A'], stats[n]['d_fixed']['B']] for n in names])
    m, lo, hi, c, se = A.simultaneous(X, N_BOOT)
    pre_diff = {n: stats[n]['pre_acc'][0] - stats[n]['pre_acc'][1] for n in names}
    return dict(weight=weight, verdict=verdict, LB=float(L[:, 0].mean()), LB_lower95=lb_lo, UB=float(L[:, 1].mean()),
                UB_upper95=ub_hi, M_hat=float(L[:, 2].mean()), M_hat_boot95=[float(np.quantile(B[:, 2], 0.025)),
                                                                             float(np.quantile(B[:, 2], 0.975))],
                max_prefix_UB=float(L[:, 1].max()),
                verified_reversals=sum(r['verified_reversal'] for r in rows.values()),
                unsettled=sum(r['unsettled'] for r in rows.values()),
                best_common={a: sum(r['best_common'] == a for r in rows.values()) for a in A.ACTIONS},
                eligibility=dict(gain=[float(m[0]), float(lo[0]), float(hi[0])], d_fixed_A=[float(m[1]), float(lo[1]),
                                 float(hi[1])], d_fixed_B=[float(m[2]), float(lo[2]), float(hi[2])]),
                pre_write_diff=pre_diff, per_prefix=rows)


# ---- E2 (A2-Targeted) --------------------------------------------------------------------------------------------------
class Ridge:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mx, self.sx = X.mean(0), X.std(0)
        self.sx[self.sx == 0] = 1.0
        Z = (X - self.mx) / self.sx
        self.my = y.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.my))
        return self

    def predict(self, X):
        return self.my + ((np.asarray(X, float) - self.mx) / self.sx) @ self.w


def group_uids(rec: dict, cond: str) -> dict:
    c = rec['conditions'][cond]
    return dict(candA=rec['first']['A'], evictA=c['evict']['A'], candB=rec['first']['B'], evictB=c['evict']['B'])


def public_block(rec: dict, cond: str, order) -> list:
    """16 public features for one row: base log-prob mean/min of each group, mean question length of each group,
    insertion sequence mean/min of the two eviction groups (PLAN_A23 §2.3)."""
    g = group_uids(rec, cond)
    blp = rec['conditions'][cond]['states']['0']['base_lp']
    f = []
    for name in order:
        v = [blp[u] for u in g[name]]
        f += [float(np.mean(v)), float(np.min(v))]
    for name in order:
        f.append(float(np.mean([rec['question_chars'][u] for u in g[name]])))
    for name in order:
        if name.startswith('evict'):
            v = [rec['seq_of'][u] for u in g[name]]
            f += [float(np.mean(v)), float(np.min(v))]
    return f


def r_block(R: dict, order) -> list:
    return [R[f'{g}.{m}.{s}'] for g in order for m in ('lp', 'fired', 'norm') for s in ('mean', 'min')]


ORDER = dict(A=('candA', 'evictA', 'candB', 'evictB'), B=('candB', 'evictB', 'candA', 'evictA'))


def rows_of(recs: dict, names, cond: str, use_r: bool, swap: bool = False):
    """Per (prefix, state): features of the A row and the B row, and the targets (G0 increment over KEEP)."""
    out = []
    for n in names:
        rec = recs[n]
        G = A.prefix_stats(view(rec, cond), WEIGHT)['G']           # states x actions x futures
        mu = G.mean(axis=2)
        for s in (0, 1):
            R = rec['conditions'][cond]['states'][str(1 - s if swap else s)]['R']
            feats = {}
            for lab in ('A', 'B'):
                f = public_block(rec, cond, ORDER[lab])
                if use_r:
                    f += r_block(R, ORDER[lab])
                feats[lab] = f
            out.append(dict(prefix=n, s=s, fA=feats['A'], fB=feats['B'], yA=mu[s, 1] - mu[s, 0],
                            yB=mu[s, 2] - mu[s, 0], mu=mu[s]))
    return out


def fit(rows, alpha):
    X = [r['fA'] for r in rows] + [r['fB'] for r in rows]
    y = [r['yA'] for r in rows] + [r['yB'] for r in rows]
    return Ridge(alpha).fit(X, y)


def choose(model, row) -> int:
    pa, pb = float(model.predict([row['fA']])[0]), float(model.predict([row['fB']])[0])
    if pa <= 0 and pb <= 0:
        return 0
    return 1 if pa >= pb else 2


def value(rows, model) -> float:
    return float(np.mean([r['mu'][choose(model, r)] for r in rows]))


def pick_alpha(rows, names) -> float:
    best, best_v = None, -np.inf
    for alpha in ALPHAS:
        v = np.mean([value([r for r in rows if r['prefix'] == n], fit([r for r in rows if r['prefix'] != n], alpha))
                     for n in names])
        if v > best_v + 1e-15 or (abs(v - best_v) <= 1e-15 and best is not None and alpha > best):
            best, best_v = alpha, v
    return best


def folds(names) -> list:
    order = sorted(names, key=lambda n: h('cap1-addon-fold', n))
    half = len(order) // 2
    return [order[:half], order[half:]]


def e2(recs: dict, cond: str = 'targeted') -> dict:
    names = sorted(recs)
    fs = folds(names)
    costs = unit_costs(recs, cond)
    chosen = {arm: {} for arm in ('real', 'swapped', 'public', 'best_shared')}
    alphas = {}
    for k in (0, 1):
        train, test = fs[k], fs[1 - k]
        for arm, use_r in (('real', True), ('public', False)):
            tr = rows_of(recs, train, cond, use_r)
            alpha = pick_alpha(tr, train)
            alphas[f'{arm}_fold{k}'] = alpha
            model = fit(tr, alpha)
            for r in rows_of(recs, test, cond, use_r):
                chosen[arm][(r['prefix'], r['s'])] = (choose(model, r), r['mu'])
            if arm == 'real':
                for r in rows_of(recs, test, cond, True, swap=True):
                    chosen['swapped'][(r['prefix'], r['s'])] = (choose(model, r), r['mu'])
    for n in names:
        mu = A.prefix_stats(view(recs[n], cond), WEIGHT)['G'].mean(axis=2)
        b = int(np.argmax(mu.mean(axis=0)))
        for s in (0, 1):
            chosen['best_shared'][(n, s)] = (b, mu[s])
    cost = dict(real=costs['real'], swapped=costs['real'], public=costs['public'], best_shared=0.0)
    per_prefix = {arm: np.array([np.mean([chosen[arm][(n, s)][1][chosen[arm][(n, s)][0]] for s in (0, 1)])
                                 - WEIGHT * cost[arm] for n in names]) for arm in chosen}
    X = np.column_stack([per_prefix['real'] - per_prefix['swapped'], per_prefix['real'] - per_prefix['public']])
    m, lo, hi, c, se = A.simultaneous(X, N_BOOT, seed=2)
    changed = float(np.mean([chosen['real'][k][0] != chosen['swapped'][k][0] for k in chosen['real']]))
    shares = {arm: {a: int(sum(v[0] == i for v in chosen[arm].values())) for i, a in enumerate(A.ACTIONS)}
              for arm in chosen}
    holds = bool(lo[0] > 0 and lo[1] > 0.01)
    return dict(condition=cond, folds=fs, alphas=alphas, costs=costs,
                means={arm: float(v.mean()) for arm, v in per_prefix.items()},
                real_minus_swapped=dict(est=float(m[0]), lo=float(lo[0]), hi=float(hi[0])),
                real_minus_public=dict(est=float(m[1]), lo=float(lo[1]), hi=float(hi[1])), critical=float(c),
                choice_changed_by_swap=changed, action_counts=shares, e2_holds=holds,
                per_prefix={arm: v.tolist() for arm, v in per_prefix.items()})


def unit_costs(recs: dict, cond: str) -> dict:
    """Selection cost in units of the measured 8-fact compile + install (PLAN.md §2): readouts of the current table and
    of the base for the reading arms, the base only for the public arm."""
    comp = [x[3] for r in recs.values() for x in r['clock']['compile'] if x[0] in ('event1', 'event2')]
    inst = [x[1] for r in recs.values() for x in r['clock']['install'] if '_event1_' in x[0] and not x[0].endswith('KEEP')]
    unit = float(np.mean(comp) + np.mean(inst))
    rd = [x for r in recs.values() for x in r['clock']['readout'] if x[0] == cond]
    cur, base = float(np.mean([x[3] for x in rd])), float(np.mean([x[4] for x in rd]))
    return dict(unit_seconds=unit, readout_current_seconds=cur, readout_base_seconds=base,
                real=(cur + base) / unit, public=base / unit)


# ---- A2 checks and A3 --------------------------------------------------------------------------------------------------
def a2_checks(recs: dict) -> dict:
    out = {}
    for n, r in recs.items():
        c = r['checks']
        out[n] = dict(empty=c['empty_table_equals_base'], compile=c['compile_reproducible']['bitwise'],
                      public=all(c[f'public_history_identical_{x}'] for x in CONDITIONS),
                      keep=all(v['bytes_equal'] and v['rerun_identical'] for x in CONDITIONS for v in c[f'keep_{x}'].values()),
                      reload=all(y['digest_equal'] and y['eval_identical'] for x in CONDITIONS for y in c[f'reload_{x}']),
                      evict_overlap=[r['conditions'][x]['evict_overlap'] for x in CONDITIONS],
                      protection=[r['protection']['n'], r['protection']['checked']])
    out['all_ok'] = all(v['empty'] and v['compile'] and v['public'] and v['keep'] and v['reload']
                        and v['evict_overlap'] == [0, 0] for k, v in out.items() if k != 'all_ok')
    return out


def a3_summary(run: Path) -> dict:
    recs = A.load(run)
    res = A.analyze(recs, N_BOOT)
    e = res['e1']['0.001']
    n = len(recs)
    res['extra'] = dict(
        n_prefixes=n, futures={k: len(v['futures']) for k, v in recs.items()},
        max_prefix_UB=max(r['UB'] for r in e['per_prefix'].values()),
        detection_rate_upper95=float(1 - 0.05 ** (1 / n)) if e['verified_reversals'] == 0 else None,
        compile_bitwise=all(r['checks']['compile_reproducible']['bitwise'] for r in recs.values()),
        five_checks_ok=bool(res['checks_all_ok'] and all(r['checks']['compile_reproducible']['bitwise']
                                                         for r in recs.values())))
    return res


def analyze(root: Path) -> dict:
    out = dict(plan='capacity/addon/PLAN_A23.md')
    if (root / 'calibration.json').exists():
        cal = json.loads((root / 'calibration.json').read_text(encoding='utf-8'))
        out['calibration'] = {k: cal[k] for k in ('factor', 'mean_drop', 'in_band', 'target', 'band')}
    a2 = root / 'a2'
    if a2.is_dir() and list(a2.glob('prefix_*.json.gz')):
        recs = load_dir(a2)
        out['a2'] = dict(prefixes=sorted(recs), checks=a2_checks(recs),
                         e1={cond: {str(w): e1_summary(recs, cond, w) for w in A.WEIGHTS} for cond in CONDITIONS},
                         e2=e2(recs, 'targeted'), e2_disjoint_descriptive=e2(recs, 'disjoint'))
        t = out['a2']['e1']['targeted']['0.001']
        out['a2']['mechanism_supported'] = bool(t['verdict'] == 'GO_E2' and out['a2']['e2']['e2_holds'])
    a3 = root / 'a3'
    if a3.is_dir() and list(a3.glob('prefix_*.json.gz')):
        out['a3'] = a3_summary(a3)
    dest = root / 'a23_analysis.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(A.jsonable(out), indent=1) + '\n', encoding='utf-8')
    tmp.replace(dest)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root')
    a = ap.parse_args(argv)
    res = analyze(Path(a.root))
    if 'a2' in res:
        for cond in CONDITIONS:
            e = res['a2']['e1'][cond]['0.001']
            print('A2', cond, e['verdict'], 'M', round(e['M_hat'], 5), 'LB lower', round(e['LB_lower95'], 5),
                  'UB upper', round(e['UB_upper95'], 5), 'verified', e['verified_reversals'])
        print('A2 E2', res['a2']['e2']['means'], res['a2']['e2']['real_minus_swapped'], res['a2']['e2']['real_minus_public'])
    if 'a3' in res:
        e = res['a3']['e1']['0.001']
        print('A3', e['verdict'], 'UB', e['UB'], 'UB upper', e['UB_upper95'], 'verified', e['verified_reversals'],
              res['a3']['extra'])


if __name__ == '__main__':
    main()
