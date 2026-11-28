"""A4 analysis (mir/addon/PLAN_A4.md §2.2–2.4, §3.5), run on CPU.

  python a4_analysis.py gate RUNS/a4a_c10 --out RUNS/a4b_mode.json      the A4b branch condition (host, after A4a C10)
  python a4_analysis.py validate RUNS                                    completeness and provenance only
  python a4_analysis.py analyze RUNS [--old-c10 DIR --old-mini DIR]      writes RUNS/a4_analysis.json

Streams are the statistical unit: paired two-sided 95% t intervals and stream-bootstrap percentile intervals
(10,000 resamples, seed 20261128) from mir_analysis.summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MIR = HERE.parent
sys.path.insert(0, str(MIR))
sys.path.insert(0, str(HERE))
import a4_run as ar  # noqa: E402
import mir_analysis as ma  # noqa: E402

STREAMS = tuple(range(15))
READS = tuple(ar.A4B['reads'])
PRIMARY_READ = 50
METRICS = ('main', 'old', 'cur')
B_CONTRASTS = (('own', 'random'), ('own', 'swap'), ('swap', 'random'), ('own', 'public'), ('public', 'random'))
NAMES = {('own', 'random'): 'delta_mir', ('own', 'swap'): 'delta_match', ('swap', 'random'): 'delta_borrow',
         ('own', 'public'): 'own_public', ('public', 'random'): 'public_random'}
MATCH_ABS, MATCH_SHARE, NULL_ABS, NULL_SHARE = 0.0020, 0.20, 0.0025, 0.25
A4A_QUANT = ('final_acc', 'forgetting', 'peak_old', 'end_old')


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def registered_freeze_sha() -> str:
    return hashlib.sha256(ar.FREEZE.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def check_manifest(run_dir: Path, names: set):
    man = run_dir / 'manifest.json'
    if not man.exists():
        return False
    m = json.loads(man.read_text(encoding='utf-8'))
    for name, h in m.items():
        require(hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == h, f'manifest mismatch: {name}')
    require(names <= set(m), f'{run_dir.name}: manifest lacks result files')
    return True


# ---- A4a ----------------------------------------------------------------------------------------------------------
def load_a4a(run_dir: Path, dataset: str, freeze_sha: str | None = None) -> dict:
    want = {ar.job_path(run_dir, 'a4a', i, arm).name for i in STREAMS for arm in ar.ARMS}
    have = {p.name for p in run_dir.glob('*_s*.json.gz')}
    require(have == want, f'{run_dir.name}: expected 60 arm files; missing {sorted(want - have)[:6]}, '
                          f'unexpected {sorted(have - want)[:6]}')
    info = json.loads(ar.DATA_INFO[dataset].read_text(encoding='utf-8'))
    cfg = ar.a4a_config_record(ar.A4A[dataset])
    recs, freezes = {}, set()
    for i in STREAMS:
        for arm in ar.ARMS:
            r = ar.read_json_gz(ar.job_path(run_dir, 'a4a', i, arm))
            require(r['job'] == 'a4a' and r['dataset'] == dataset and r['stream'] == i and r['arm'] == arm,
                    f'{dataset} {i} {arm}: wrong identity')
            require(r['config'] == cfg, f'{dataset} {i} {arm}: config differs from the plan')
            require(r['provenance']['data_arrays_sha256'] == info['arrays'], f'{dataset} {i} {arm}: data digest')
            freezes.add(r['provenance']['freeze_sha256'])
            T = len(r['tasks'])
            res = r['result']
            require(len(res['param_sha256']) == T and len(res['acc_matrix']) == T, f'{dataset} {i} {arm}: incomplete')
            require(('recal' in res) == (arm in ar.RECAL_ARMS), f'{dataset} {i} {arm}: recalibration record')
            recs[(i, arm)] = r
    require(len(freezes) == 1, f'{dataset}: results from more than one freeze')
    if freeze_sha is not None:
        require(freezes == {freeze_sha}, f'{dataset}: results do not belong to the registered A4 freeze')
    return recs


def a4a_checks(recs: dict) -> dict:
    """PLAN_A4 §2.2 item 1, per stream."""
    out = dict(weights_er_erbn=[], weights_mirclean_mirorig=[], replays_er_erbn=[], replays_mir_pair=[],
               cand_three=[], memory_four=[], buffers_differ_er_erbn=[], buffers_differ_mir_pair=[])
    for i in STREAMS:
        g = {arm: recs[(i, arm)]['result'] for arm in ar.ARMS}
        out['weights_er_erbn'].append(g['ER']['param_sha256'] == g['ER-BN']['param_sha256'])
        out['weights_mirclean_mirorig'].append(g['MIR-clean']['param_sha256'] == g['MIR-orig']['param_sha256'])
        out['replays_er_erbn'].append(g['ER']['replay_ids_sha256'] == g['ER-BN']['replay_ids_sha256'])
        out['replays_mir_pair'].append(g['MIR-clean']['replay_ids_sha256'] == g['MIR-orig']['replay_ids_sha256'])
        out['cand_three'].append(len({g[a]['cand_ids_sha256'] for a in ('ER-BN', 'MIR-clean', 'MIR-orig')}) == 1)
        out['memory_four'].append(len({g[a]['memory_sha256'] for a in ar.ARMS}) == 1)
        out['buffers_differ_er_erbn'].append(g['ER']['buffer_sha256'][-1] != g['ER-BN']['buffer_sha256'][-1])
        out['buffers_differ_mir_pair'].append(g['MIR-clean']['buffer_sha256'][-1] != g['MIR-orig']['buffer_sha256'][-1])
    out['all_pass'] = all(all(v) for v in out.values())
    return out


def old_record_checks(recs: dict, old_dir: Path | None) -> dict | None:
    """PLAN_A4 §2.2 item 2: the new ER and MIR-orig against the earlier runs' ER and MIR records."""
    if old_dir is None or not old_dir.is_dir():
        return None
    out = {}
    for new_arm, old_arm in (('ER', 'ER'), ('MIR-orig', 'MIR')):
        rows = []
        for i in STREAMS:
            p = old_dir / f'stream_{i:02d}.json.gz'
            if not p.exists():
                rows.append(None)
                continue
            old = ar.read_json_gz(p)['arms'][old_arm]
            new = recs[(i, new_arm)]['result']
            rows.append({k: new[k] == old[k] for k in ('acc_matrix', 'final_acc', 'forgetting', 'param_fingerprint',
                                                       'memory_sha256', 'replays')})
        out[new_arm] = dict(per_stream=rows, identical_streams=sum(bool(r) and all(r.values()) for r in rows),
                            compared=sum(r is not None for r in rows))
    return out


def a4a_values(recs: dict) -> dict:
    """Per-stream arrays of the §2.3 quantities, for each arm and the two recalibrated arms."""
    v = {}
    for arm in ar.ARMS:
        for q in A4A_QUANT:
            v[f'{arm}:{q}'] = np.array([recs[(i, arm)]['result'][q] for i in STREAMS])
    for arm in ar.RECAL_ARMS:
        for q in A4A_QUANT:
            v[f'{arm}+recal:{q}'] = np.array([recs[(i, arm)]['result']['recal'][q] for i in STREAMS])
    return v


A4A_CONTRASTS = {
    'ER-BN - ER': lambda v, q: v[f'ER-BN:{q}'] - v[f'ER:{q}'],
    'MIR-clean - ER': lambda v, q: v[f'MIR-clean:{q}'] - v[f'ER:{q}'],
    'MIR-orig - MIR-clean': lambda v, q: v[f'MIR-orig:{q}'] - v[f'MIR-clean:{q}'],
    'interaction': lambda v, q: (v[f'MIR-orig:{q}'] - v[f'MIR-clean:{q}']) - (v[f'ER-BN:{q}'] - v[f'ER:{q}']),
    'MIR-orig - ER': lambda v, q: v[f'MIR-orig:{q}'] - v[f'ER:{q}'],
    'ER+recal - ER': lambda v, q: v[f'ER+recal:{q}'] - v[f'ER:{q}'],
    'MIR-clean+recal - MIR-clean': lambda v, q: v[f'MIR-clean+recal:{q}'] - v[f'MIR-clean:{q}'],
    'ER+recal - ER-BN': lambda v, q: v[f'ER+recal:{q}'] - v[f'ER-BN:{q}'],
    'MIR-clean+recal - MIR-orig': lambda v, q: v[f'MIR-clean+recal:{q}'] - v[f'MIR-orig:{q}'],
}


def summary(x) -> dict:
    s = ma.summary(x)
    s['n_positive'] = int(np.sum(np.asarray(x) > 0))
    s['per_stream'] = [float(y) for y in x]
    return s


def analyze_a4a(recs: dict, old_dir: Path | None = None) -> dict:
    v = a4a_values(recs)
    levels = {k: dict(mean=float(x.mean()), sd=float(x.std(ddof=1))) for k, x in v.items()}
    contrasts = {name: {q: summary(f(v, q)) for q in A4A_QUANT} for name, f in A4A_CONTRASTS.items()}
    select_ms = {arm: float(np.mean([recs[(i, arm)]['result']['select_ms']['mean'] for i in STREAMS]))
                 for arm in ar.ARMS}
    seconds = {arm: float(np.mean([recs[(i, arm)]['result']['seconds'] for i in STREAMS])) for arm in ar.ARMS}
    return dict(levels=levels, contrasts=contrasts, checks=a4a_checks(recs), old_records=old_record_checks(recs, old_dir),
                select_ms=select_ms, seconds=seconds, env=sorted({json.dumps(r['env']) for r in recs.values()}))


def gate(recs_c10: dict) -> dict:
    """PLAN_A4 §2.4: clean when the paired 95% t lower limit of MIR-clean - ER (final accuracy) is above zero."""
    d = np.array([recs_c10[(i, 'MIR-clean')]['result']['final_acc'] - recs_c10[(i, 'ER')]['result']['final_acc']
                  for i in STREAMS])
    lo, hi = ma.t_interval(d)
    return dict(mode='clean' if lo > 0 else 'orig', rule='MIR-clean - ER final accuracy, paired 95% t lower > 0',
                mir_clean_minus_er=dict(mean=float(d.mean()), t95=[float(lo), float(hi)],
                                        per_stream=d.tolist()), checks=a4a_checks(recs_c10))


# ---- A4b ----------------------------------------------------------------------------------------------------------
def load_a4b(run_dir: Path, freeze_sha: str | None = None) -> list:
    want = {f'stream_{i:02d}.json.gz' for i in STREAMS}
    have = {p.name for p in run_dir.glob('stream_*.json.gz')}
    require(have == want, f'{run_dir.name}: expected streams 00-14; missing {sorted(want - have)}, '
                          f'unexpected {sorted(have - want)}')
    cfg = ar.b_config_record(ar.A4B)
    arrays = json.loads(ar.DATA_INFO['c10'].read_text(encoding='utf-8'))['arrays']
    recs, modes, freezes = [], set(), set()
    for i in STREAMS:
        r = ar.read_json_gz(run_dir / f'stream_{i:02d}.json.gz')
        require(r['job'] == 'a4b' and r['stream'] == i and r['name'] == f"{ar.A4B['set']}-{i}",
                f'A4b {i}: wrong identity')
        require(r['config'] == cfg, f'A4b {i}: config differs from the plan')
        require(r['provenance']['data_arrays_sha256'] == arrays, f'A4b {i}: data digest')
        modes.add((r['mode'], r['provenance']['mode_sha256']))
        freezes.add(r['provenance']['freeze_sha256'])
        grid = {(t, j) for t in ar.A4B['fork_tasks'] for j in ar.A4B['ckpts']}
        require(len(r['checkpoints']) == len(grid) and {(c['task'], c['step']) for c in r['checkpoints']} == grid,
                f'A4b {i}: incomplete checkpoints')
        for c in r['checkpoints']:
            require(len(c['futures']) == ar.A4B['futures'], f'A4b {i}: future count')
            for f in c['futures']:
                require(set(f['scores']) == set(ar.B_ARMS), f'A4b {i}: missing arm')
                require(all(len(f['scores'][a][s]) == len(READS) for a in ar.B_ARMS for s in (0, 1)),
                        f'A4b {i}: missing reads')
        recs.append(r)
    require(len(modes) == 1 and len(freezes) == 1, 'A4b: streams from different modes or freezes')
    if freeze_sha is not None:
        require(freezes == {freeze_sha}, 'A4b: results do not belong to the registered A4 freeze')
    return recs


def b_checkpoint_values(c: dict) -> dict:
    """Per checkpoint, each arm's mean over the two states and the futures at each read; contrasts follow."""
    out = {}
    for ri, read in enumerate(READS):
        for m in METRICS:
            lv = {a: float(np.mean([f['scores'][a][s][ri][m] for f in c['futures'] for s in (0, 1)]))
                  for a in ar.B_ARMS}
            for a in ar.B_ARMS:
                out[f'level:{read}:{m}:{a}'] = lv[a]
            for a, b in B_CONTRASTS:
                out[f'{NAMES[(a, b)]}:{read}:{m}'] = lv[a] - lv[b]
    out['own_jaccard'] = float(np.mean([np.mean(f['own_jaccard']) for f in c['futures']]))
    out['own_identical_share'] = float(np.mean([f['own_identical_steps'] / ar.A4B['block'] for f in c['futures']]))
    out['own_jaccard_step1'] = float(np.mean([f['own_jaccard'][0] for f in c['futures']]))
    out['twin_disagreement'] = c['twin_disagreement']
    out['abs_twin_gap'] = abs(c['twin_main_gap'])
    out['pre_main'] = float(np.mean([p['main'] for p in c['pre']]))
    out['mir_ms'] = float(np.mean([f['mir_ms_mean'] for f in c['futures']]))
    return out


def ratio_interval(num, den) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    g = np.random.default_rng(ma.SEED)
    idx = g.integers(0, len(num), size=(ma.N_BOOT, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return dict(point=float(num.mean() / den.mean()), boot95=[float(np.percentile(r, 2.5)),
                                                             float(np.percentile(r, 97.5))],
                share_den_nonpositive=float(np.mean(den[idx].mean(1) <= 0)))


def case_table(s: dict, ratio: dict) -> dict:
    """PLAN_A4 §3.5 at the primary read."""
    p = PRIMARY_READ
    dm, dt, db, op = (s[f'{n}:{p}:main'] for n in ('delta_mir', 'delta_match', 'delta_borrow', 'own_public'))
    c1 = dict(delta_mir_lower_above_0=dm['boot95'][0] > 0, delta_match_lower_above_0=dt['boot95'][0] > 0,
              delta_match_lower_above_abs=dt['boot95'][0] > MATCH_ABS,
              match_share_lower_above=ratio['boot95'][0] > MATCH_SHARE,
              own_public_lower_above_0=op['boot95'][0] > 0)
    case1 = (c1['delta_mir_lower_above_0'] and c1['delta_match_lower_above_0'] and
             (c1['delta_match_lower_above_abs'] or c1['match_share_lower_above']) and c1['own_public_lower_above_0'])
    c2 = dict(delta_mir_lower_above_0=dm['boot95'][0] > 0, delta_borrow_lower_above_0=db['boot95'][0] > 0,
              delta_match_upper_below_abs=dt['boot_upper_one_sided95'] < NULL_ABS,
              delta_match_upper_below_share=dt['boot_upper_one_sided95'] < NULL_SHARE * dm['mean'])
    case2 = all(c2.values())
    return dict(case=1 if case1 else 2 if case2 else 3, case1=c1, case2=c2, read=p,
                thresholds=dict(match_abs=MATCH_ABS, match_share=MATCH_SHARE, null_abs=NULL_ABS,
                                null_share=NULL_SHARE))


def analyze_a4b(recs: list) -> dict:
    per_ck = [[b_checkpoint_values(c) for c in r['checkpoints']] for r in recs]
    keys = list(per_ck[0][0])
    stream_vals = {k: np.array([np.mean([c[k] for c in s]) for s in per_ck]) for k in keys}
    s = {k: summary(v) for k, v in stream_vals.items()}
    ratio = ratio_interval(stream_vals[f'delta_match:{PRIMARY_READ}:main'],
                           stream_vals[f'delta_mir:{PRIMARY_READ}:main'])
    by_pos = {}
    for st, r in zip(per_ck, recs):
        for c, raw in zip(st, r['checkpoints']):
            by_pos.setdefault(f"task{raw['task'] + 1}_step{raw['step']}", []).append(c[f'delta_match:{PRIMARY_READ}:main'])
    base = {q: summary([r['base'][q] for r in recs]) for q in A4A_QUANT}
    return dict(mode=recs[0]['mode'], summary=s, match_share=ratio, case_table=case_table(s, ratio),
                delta_match_by_position={k: summary(v) for k, v in by_pos.items()}, base_stream=base,
                checkpoints=int(sum(len(x) for x in per_ck)),
                seconds=dict(mean_total=float(np.mean([r['seconds']['total'] for r in recs]))))


# ---- commands -----------------------------------------------------------------------------------------------------
def cmd_gate(a):
    run = Path(a.run)
    recs = load_a4a(run, 'c10', freeze_sha=registered_freeze_sha())
    g = gate(recs)
    g['a4a_c10_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run.glob('*.json.gz'))}
    out = Path(a.out)
    if out.exists():
        old = json.loads(out.read_text(encoding='utf-8'))
        require(old == g, 'an earlier, different branch decision exists')
        print('gate unchanged:', g['mode'])
        return
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(g, indent=1) + '\n', encoding='utf-8')
    tmp.replace(out)
    print('A4b mode', g['mode'], g['mir_clean_minus_er']['mean'], g['mir_clean_minus_er']['t95'],
          'checks pass' if g['checks']['all_pass'] else 'CHECKS FAILED')


def cmd_validate(a):
    runs, fz = Path(a.runs), registered_freeze_sha()
    for ds in ('c10', 'mini'):
        d = runs / f'a4a_{ds}'
        if d.is_dir():
            load_a4a(d, ds, fz)
            print(f'a4a_{ds}: 60 arm files valid; manifest checked' if check_manifest(
                d, {ar.job_path(d, 'a4a', i, arm).name for i in STREAMS for arm in ar.ARMS})
                else f'a4a_{ds}: 60 arm files valid (no manifest yet)')
    d = runs / 'a4b_c10'
    if d.is_dir():
        load_a4b(d, fz)
        print('a4b_c10: 15 streams valid; manifest checked' if check_manifest(
            d, {f'stream_{i:02d}.json.gz' for i in STREAMS}) else 'a4b_c10: 15 streams valid (no manifest yet)')


def cmd_analyze(a):
    runs, fz = Path(a.runs), registered_freeze_sha()
    out = dict(plan='mir/addon/PLAN_A4.md', freeze_sha256=fz, n_boot=ma.N_BOOT, seed=ma.SEED)
    for ds, old in (('c10', a.old_c10), ('mini', a.old_mini)):
        d = runs / f'a4a_{ds}'
        if d.is_dir():
            out[f'a4a_{ds}'] = analyze_a4a(load_a4a(d, ds, fz), Path(old) if old else None)
    if (runs / 'a4b_mode.json').exists():
        out['a4b_mode'] = json.loads((runs / 'a4b_mode.json').read_text(encoding='utf-8'))
    if (runs / 'a4b_c10').is_dir():
        out['a4b'] = analyze_a4b(load_a4b(runs / 'a4b_c10', fz))
    dest = runs / 'a4_analysis.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    tmp.replace(dest)
    for ds in ('c10', 'mini'):
        if f'a4a_{ds}' in out:
            c = out[f'a4a_{ds}']['contrasts']
            print(ds, {k: (round(v['final_acc']['mean'] * 100, 2), [round(x * 100, 2) for x in v['final_acc']['t95']])
                       for k, v in c.items()})
            print(ds, 'checks', out[f'a4a_{ds}']['checks']['all_pass'], 'old records', out[f'a4a_{ds}']['old_records'] and
                  {k: (v['identical_streams'], v['compared']) for k, v in out[f'a4a_{ds}']['old_records'].items()})
    if 'a4b' in out:
        print('a4b case', out['a4b']['case_table']['case'], out['a4b']['case_table'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gate')
    g.add_argument('run')
    g.add_argument('--out', required=True)
    v = sub.add_parser('validate')
    v.add_argument('runs')
    z = sub.add_parser('analyze')
    z.add_argument('runs')
    z.add_argument('--old-c10')
    z.add_argument('--old-mini')
    a = ap.parse_args()
    try:
        dict(gate=cmd_gate, validate=cmd_validate, analyze=cmd_analyze)[a.cmd](a)
    except (OSError, KeyError, ValueError) as exc:
        ap.exit(1, f'A4 analysis stopped: {exc}\n')


if __name__ == '__main__':
    main()
