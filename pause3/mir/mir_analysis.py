"""Analysis for the Pause3 MIR experiment (mir/PLAN.md §3, §5, §6), run on the laptop CPU.

  python mir_analysis.py RUN_DIR      writes RUN_DIR/analysis.json and prints a summary
  python mir_analysis.py --confirm [--validate-only] RUN_DIR     requires the complete frozen miniImageNet run

Eligibility: paired differences of the final average accuracy across streams (two-sided 95% t interval; PASS if the
lower limit of MIR - ER is above zero), with stream-bootstrap intervals alongside.
Forks: per checkpoint, means over the two states and the futures; per stream, means over checkpoints; across streams,
stream-bootstrap percentile intervals (10,000 resamples) and t intervals. Delta_sep subtracts, at each checkpoint, the
tried batch with the highest mean over both states and all futures. Gate: eligibility PASS and n* x 25 T <= 15 h.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mir_confirm as confirm  # noqa: E402

N_BOOT, SEED = 10_000, 20261128
TAU, HALF_WIDTH = 0.005, 0.0025
BUDGET_H, SCALE = 15.0, 25.0
ROLES = ('own', 'swap', 'public', 'random')
CONTRASTS = (('own', 'swap'), ('own', 'public'), ('own', 'random'), ('swap', 'random'), ('public', 'random'))


def load(run_dir: Path) -> list:
    return [confirm.read_stream(p) for p in sorted(run_dir.glob('stream_*.json.gz'))]


def role_of(c: dict, s: int) -> dict:
    i = c['role_index']
    return dict(own=i[f'pick{s}'], swap=i[f'pick{1 - s}'], public=i['public'], random=i['random'])


def checkpoint_values(c: dict) -> dict:
    """Per-checkpoint quantities (PLAN §5), each averaged over the two states and the futures."""
    nf = len(c['window'][0][0])
    out = {}
    for key in ('main', 'old', 'cur'):
        w = {r: np.mean([[c['window'][s][role_of(c, s)[r]][f][key] for f in range(nf)] for s in (0, 1)])
             for r in ROLES}
        im = {r: np.mean([c['immediate'][s][role_of(c, s)[r]][key] for s in (0, 1)]) for r in ROLES}
        if 'after10' in c:
            secondary = {r: np.mean([[score[key] for score in c['after10'][s][role_of(c, s)[r]]] for s in (0, 1)])
                         for r in ROLES}
        for a, b in CONTRASTS:
            out[f'{key}:{a}-{b}'] = w[a] - w[b]
            out[f'immediate_{key}:{a}-{b}'] = im[a] - im[b]
            if 'after10' in c:
                out[f'after10_{key}:{a}-{b}'] = secondary[a] - secondary[b]
        for r in ROLES:
            out[f'level_{key}:{r}'] = w[r]
    common = [np.mean([c['window'][s][d][f]['main'] for s in (0, 1) for f in range(nf)])
              for d in range(len(c['batches']))]
    own = np.mean([c['window'][s][role_of(c, s)['own']][f]['main'] for s in (0, 1) for f in range(nf)])
    mir_only = [common[c['role_index']['pick0']], common[c['role_index']['pick1']]]
    out['delta_sep'] = own - max(common)
    out['delta_sep_mir_pair'] = own - max(mir_only)
    out['best_common_is'] = [r for r in ('pick0', 'pick1', 'public', 'random')
                             if c['role_index'][r] == int(np.argmax(common))]
    for r in ROLES:
        out[f'old_change:{r}'] = np.mean([c['window'][s][role_of(c, s)[r]][f]['old'] - c['pre'][s]['old']
                                          for s in (0, 1) for f in range(nf)])
    out['per_future_own_swap'] = [np.mean([c['window'][s][role_of(c, s)['own']][f]['main']
                                           - c['window'][s][role_of(c, s)['swap']][f]['main'] for s in (0, 1)])
                                  for f in range(nf)]
    out.update(jaccard=c['jaccard'], identical=float(c['identical']), spearman=c['spearman'],
               disagreement=c['twin_disagreement'], abs_twin_gap=abs(c['twin_main_gap']),
               mir_ms=float(np.mean(c['mir_ms'])), public_ms=c['public_ms'],
               pre_main=float(np.mean([p['main'] for p in c['pre']])))
    return out


def t_interval(x, level=0.95, sided=2):
    x = np.asarray(x, float)
    n, m, sd = len(x), float(np.mean(x)), float(np.std(x, ddof=1))
    q = stats.t.ppf(1 - (1 - level) / sided, n - 1)
    return m - q * sd / np.sqrt(n), m + q * sd / np.sqrt(n)


def boot_means(x, seed=SEED):
    x = np.asarray(x, float)
    g = np.random.default_rng(seed)
    return x[g.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)


def summary(x) -> dict:
    x = np.asarray(x, float)
    bm = boot_means(x)
    lo, hi = t_interval(x)
    t1 = t_interval(x, 0.95, 1)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)),
                boot95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                boot_lower_one_sided95=float(np.percentile(bm, 5)), t95=[float(lo), float(hi)],
                t_lower_one_sided95=float(t1[0]), author_pm=float(2 * x.std() / np.sqrt(len(x))),
                boot_upper_one_sided95=float(np.percentile(bm, 95)), t_upper_one_sided95=float(t1[1]))


AUTHOR = dict(c10=dict(table='Table 2, M = 100 per class', ER=dict(acc='41.3 ± 1.9', forgetting='23.3 ± 2.9'),
                       MIR=dict(acc='47.6 ± 1.1', forgetting='17.4 ± 2.1')),
              mini=dict(table='Table 4, 100 memories per class, 3 updates per incoming batch',
                        ER=dict(acc='24.7 ± 0.7', forgetting='23.5 ± 1.0'),
                        MIR=dict(acc='25.2 ± 0.6', forgetting='18.0 ± 0.8')))


def outcome_table(elig: dict, forks: dict) -> dict:
    """paper.md §6.2 outcome table as made concrete in PLAN_CONFIRM §5 (binding for the confirmation only).
    Fork contrasts use the stream-bootstrap percentiles; MIR - ER uses the t interval, as for eligibility."""
    os_, op, sr, ds = forks['main:own-swap'], forks['main:own-public'], forks['main:swap-random'], forks['delta_sep']
    r1 = dict(own_swap_lower_above_tau=os_['boot95'][0] > TAU, own_public_lower_above_0=op['boot95'][0] > 0,
              delta_sep_one_sided_lower_above_0=ds['boot_lower_one_sided95'] > 0)
    r2 = dict(mir_er_t_lower_above_0=elig['diff']['MIR-ER']['t95'][0] > 0,
              swap_random_lower_above_0=sr['boot95'][0] > 0,
              own_swap_one_sided_upper_below_tau=os_['boot_upper_one_sided95'] < TAU)
    row = 1 if all(r1.values()) else 2 if all(r2.values()) else 3
    # Report each inference even when the composite row has a missing component.
    if r1['own_swap_lower_above_tau']:
        practical = 'exceeds_threshold'
    elif r2['own_swap_one_sided_upper_below_tau']:
        practical = 'positive_gain_at_threshold_excluded'
    else:
        practical = 'unresolved'
    direction = 'unresolved'
    if os_['boot95'][0] > 0:
        direction = 'own_higher'
    elif os_['boot95'][1] < 0:
        direction = 'swapped_higher'
    components = dict(
        own_swap=dict(practical=practical, direction=direction, two_sided95=os_['boot95'],
                      upper_one_sided95=os_['boot_upper_one_sided95']),
        own_public=dict(advantage_detected=r1['own_public_lower_above_0'], two_sided95=op['boot95']),
        own_best_common=dict(advantage_detected=r1['delta_sep_one_sided_lower_above_0'],
                             lower_one_sided95=ds['boot_lower_one_sided95']),
        swap_random=dict(advantage_detected=r2['swap_random_lower_above_0'], two_sided95=sr['boot95']),
        whole_stream_mir_er=dict(advantage_detected=r2['mir_er_t_lower_above_0'],
                                 paired_t95=elig['diff']['MIR-ER']['t95']))
    notes = [f'local own vs swapped: practical positive gain {practical}; matching direction {direction}',
             f'own vs the public rule: advantage {"detected" if r1["own_public_lower_above_0"] else "not detected"}',
             'own vs the best common batch in the tested menu: advantage ' +
             ('detected' if r1['delta_sep_one_sided_lower_above_0'] else 'not detected'),
             'swapped vs random: advantage ' + ('detected' if r2['swap_random_lower_above_0'] else 'not detected'),
             'whole-stream MIR vs ER baseline: advantage ' +
             ('detected' if r2['mir_er_t_lower_above_0'] else 'not detected')]
    return dict(row=row, row1=r1, row2=r2, components=components, notes=notes, tau=TAU)


def n_star(sd: float, target=HALF_WIDTH, n_max=100_000) -> int:
    for n in range(2, n_max):
        if stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) <= target:
            return n
    return n_max


def variance_components(cube: np.ndarray) -> dict:
    """Balanced nested design streams x checkpoints x futures (method of moments)."""
    a, b, n = cube.shape
    g = cube.mean()
    mi = cube.mean(axis=(1, 2))
    mij = cube.mean(axis=2)
    ms_a = b * n * np.sum((mi - g) ** 2) / (a - 1)
    ms_b = n * np.sum((mij - mi[:, None]) ** 2) / (a * (b - 1))
    ms_e = np.sum((cube - mij[:, :, None]) ** 2) / (a * b * (n - 1))
    return dict(stream=float(max((ms_a - ms_b) / (b * n), 0)), checkpoint=float(max((ms_b - ms_e) / n, 0)),
                future=float(ms_e), design=dict(streams=a, checkpoints=b, futures=n))


def load_for_analysis(run_dir: Path, confirmation: bool, registered_freeze: Path | None = None) -> list:
    if (confirmation or run_dir.name == 'mini_confirm' or (run_dir / 'mini_info.json').exists()
            or (run_dir / 'confirm_freeze.json').exists()):
        return confirm.validated_streams(run_dir, registered_freeze)
    res = load(run_dir)
    if not res:
        raise ValueError(f'no stream files in {run_dir}')
    if any(r['config'].get('spec') == 'mini' or r['config'].get('set') == 'mini-confirm'
           or r.get('name', '').startswith('mini-confirm-') or 'provenance' in r for r in res):
        return confirm.validated_streams(run_dir, registered_freeze)
    specs = {r['config'].get('spec') for r in res}
    if len(specs) != 1 or None in specs:
        raise ValueError('missing or mixed dataset specification')
    return res


def analyze(run_dir: Path, confirmation: bool = False, *, registered_freeze: Path | None = None) -> dict:
    res = load_for_analysis(run_dir, confirmation or registered_freeze is not None, registered_freeze)
    spec = res[0]['config']['spec']
    arms = {a: np.array([r['arms'][a]['final_acc'] for r in res]) for a in ('ER', 'ER-C', 'MIR')}
    forget = {a: np.array([r['arms'][a]['forgetting'] for r in res]) for a in ('ER', 'ER-C', 'MIR')}
    elig_diff = arms['MIR'] - arms['ER']
    lo, hi = t_interval(elig_diff)
    eligibility = dict(
        verdict='PASS' if lo > 0 else 'FAIL', streams=[r['stream'] for r in res],
        final_acc={a: summary(v) for a, v in arms.items()}, forgetting={a: summary(v) for a, v in forget.items()},
        diff={'MIR-ER': summary(elig_diff), 'MIR-ER-C': summary(arms['MIR'] - arms['ER-C']),
              'ER-C-ER': summary(arms['ER-C'] - arms['ER'])},
        forgetting_diff={'MIR-ER': summary(forget['MIR'] - forget['ER'])},
        per_stream={a: v.tolist() for a, v in arms.items()},
        select_ms={a: float(np.mean([r['arms'][a]['select_ms']['mean'] for r in res])) for a in arms},
        seconds={a: float(np.mean([r['arms'][a]['seconds'] for r in res])) for a in arms})
    if spec == 'c10':
        eligibility['author_table2_m100'] = {k: v for k, v in AUTHOR['c10'].items() if k != 'table'}
    else:
        eligibility['author_reference'] = AUTHOR.get(spec)

    per_ck = [[checkpoint_values(c) for c in r['forks']] for r in res]
    keys = [k for k, v in per_ck[0][0].items() if np.isscalar(v)]
    stream_vals = {k: np.array([np.mean([c[k] for c in s]) for s in per_ck]) for k in keys}
    forks = {k: summary(v) for k, v in stream_vals.items()}
    d = stream_vals['main:own-swap']
    cube = np.array([[c['per_future_own_swap'] for c in s] for s in per_ck])
    best = {}
    for s in per_ck:
        for c in s:
            for r in c['best_common_is']:
                best[r] = best.get(r, 0) + 1
    by_task = {}
    for s, r in zip(per_ck, res):
        for c, raw in zip(s, r['forks']):
            by_task.setdefault(f"task{raw['task'] + 1}_step{raw['step']}", []).append(c['main:own-swap'])
    ns = n_star(float(d.std(ddof=1)))
    times = json.loads((run_dir / 'run_times.json').read_text()) if (run_dir / 'run_times.json').exists() else None
    T_h = times['run_seconds'] / len(res) / 3600 if times else None
    proj = ns * SCALE * T_h if T_h else None
    gate = dict(eligibility=eligibility['verdict'], n_star=ns, sd_stream_own_swap=float(d.std(ddof=1)),
                T_hours_per_stream=T_h, projected_confirm_hours=proj, budget_hours=BUDGET_H,
                precision_ok=bool(proj is not None and proj <= BUDGET_H),
                go_confirm=bool(eligibility['verdict'] == 'PASS' and proj is not None and proj <= BUDGET_H))
    out = dict(plan='mir/PLAN_CONFIRM.md' if spec == 'mini' else 'mir/PLAN.md', spec=spec, tau=TAU,
               half_width_target=HALF_WIDTH, n_boot=N_BOOT, seed=SEED, eligibility=eligibility,
               forks=dict(summary=forks, per_stream={k: v.tolist() for k, v in stream_vals.items()},
                          variance_components_own_swap=variance_components(cube),
                          best_common_counts=best, own_swap_by_position={k: summary(v) for k, v in by_task.items()},
                          checkpoints=int(sum(len(s) for s in per_ck)),
                          identical_checkpoints=int(sum(c['identical'] for s in per_ck for c in s))),
               outcome_table=outcome_table(eligibility, forks), run_times=times)
    if spec == 'mini':
        out['endpoints'] = dict(unit='subsequent optimizer updates after the decision update',
                                primary=dict(updates=32, contrast='main:own-swap'),
                                secondary=dict(updates=10, contrast='after10_main:own-swap'),
                                immediate=dict(updates=0, contrast='immediate_main:own-swap'))
    else:                      # the dev gate (PLAN §6); the outcome table is descriptive here
        out['gate'] = gate
    return out


def main():
    parser = argparse.ArgumentParser(description='MIR stream analysis')
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--confirm', action='store_true', help='require the 15 frozen miniImageNet streams')
    parser.add_argument('--validate-only', action='store_true', help='verify a confirmation run without scoring it')
    parser.add_argument('--registered-freeze', type=Path, help='independently archived copy of the original freeze '
                        '(default: mir/confirm_freeze.json beside the frozen code)')
    args = parser.parse_args()
    run_dir = args.run_dir
    try:
        if args.validate_only:
            confirm.validated_streams(run_dir, args.registered_freeze)
            print('validated 15 confirmation streams')
            return
        out = analyze(run_dir, args.confirm, registered_freeze=args.registered_freeze)
    except (OSError, EOFError, KeyError, ValueError, TypeError, IndexError) as exc:
        parser.exit(1, f'Input validation failed: {exc}\n')
    dest = run_dir / 'analysis.json'
    tmp = dest.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    tmp.replace(dest)
    e, f = out['eligibility'], out['forks']['summary']
    print('eligibility', e['verdict'], 'MIR-ER', e['diff']['MIR-ER']['mean'], e['diff']['MIR-ER']['t95'])
    for k in ('main:own-swap', 'main:own-public', 'main:own-random', 'main:swap-random', 'main:public-random',
              'delta_sep'):
        print(k, f[k]['mean'], f[k]['boot95'], 'one-sided lower', f[k]['boot_lower_one_sided95'])
    print('outcome table', out['outcome_table'])
    if 'gate' in out:
        print('gate', out['gate'])


if __name__ == '__main__':
    main()
