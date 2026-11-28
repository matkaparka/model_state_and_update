"""A1 runner and analysis (mlp/addon/PLAN_A1.md). Laptop CPU, numpy.

  python a1_run.py pipeline --out runs/a1        acceptance -> dev scan -> L* (and NL if triggered) -> confirmation
                                                  -> E2 development -> E2 -> analysis, all by the frozen rules
  python a1_run.py analyze --out runs/a1         recompute a1_analysis.json from the stored runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MLP = HERE.parent
sys.path.insert(0, str(MLP))
sys.path.insert(0, str(HERE))
import a1_e2 as E2  # noqa: E402
import a1_env as E  # noqa: E402
import p3m_accept as PA  # noqa: E402
import p3m_core as C  # noqa: E402
import p3m_e1 as P1  # noqa: E402

FREEZE = HERE / 'a1_freeze.json'
FROZEN = ('PLAN_A1.md', 'a1_env.py', 'a1_e2.py', 'a1_run.py', 'test_a1.py')
IMPORTED = ('../p3m_core.py', '../p3m_e1.py', '../p3m_accept.py')
N_DEV, F_DEV, N_CONF, F_CONF, N_E2DEV, F_E2DEV = 16, 8, 64, 16, 128, 8
DELTA = 0.01
WORKERS = min(16, os.cpu_count() or 1)


# ---- freeze --------------------------------------------------------------------------------------------------------
def lf_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def freeze_files() -> dict:
    return {name: lf_sha(HERE / name) for name in (*FROZEN, *IMPORTED)}


def check_freeze() -> str:
    raw = FREEZE.read_bytes().replace(b'\r\n', b'\n')
    if json.loads(raw)['files'] != freeze_files():
        raise SystemExit('a1_freeze.json does not match the checkout')
    return hashlib.sha256(raw).hexdigest()


# ---- acceptance ----------------------------------------------------------------------------------------------------
def accept_stream(fam, th_w, policy, stream):
    pan = E.make_panels(fam, stream, th_w)
    th, n_w, acts, fbs, curve = th_w, 0, {}, {}, []
    for t in range(1, C.T + 1):
        a = PA.POLICIES[policy](t, fam, acts, fbs)
        new = th
        if a != C.K:
            X, y = E.stream_batch(fam, stream, t, a)
            new = E.future_write(fam, th, a, X, y, stream, t)
            n_w += 1
        fbs[t], acts[t] = E.feedback(fam, stream, t, th, new), a
        th = C.from_bytes(C.to_bytes(new))
        ev = E.evaluate(th, pan, fam.width)
        curve.append([ev['q_A'], ev['q_B'], ev['d_A'], ev['d_B']])
    ev = E.evaluate(th, pan, fam.width)
    return dict(**ev, n_writes=n_w, J={str(lam): C.utility(ev, fam.p, n_w, lam) for lam in (0.0, 0.001, 0.002)},
                curve=curve)


def accept_family(args):
    split, fid, n_streams, source, width = args
    fam = E.make_fam(split, fid, E.Learner(source, width))
    th_w = E.warmup(fam, 0)
    warm = []
    for s in range(n_streams):
        pan = E.make_panels(fam, 2000 + s, th_w)
        warm.append([E.accuracy(th_w, pan.dx[t], pan.dy[t], t, width) for t in (C.A, C.B)] +
                    [E.accuracy(th_w, pan.qx[t], pan.qy[t], t, width) for t in (C.A, C.B)])
    res = {pol: [accept_stream(fam, th_w, pol, 2000 + s) for s in range(n_streams)] for pol in PA.ACCEPT_POLICIES}
    return dict(fid=fid, p=fam.p, by_lr={str(E.LR): dict(warm=np.mean(warm, 0).tolist(), streams=res)})


def run_accept(out: Path, source, width, split) -> dict:
    jobs = [(split, f, 4, source, width) for f in range(16)]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        fams = sorted(ex.map(accept_family, jobs), key=lambda r: r['fid'])
    sm = PA.summarize(fams, str(E.LR), PA.ACCEPT_POLICIES)
    sm['criteria'] = PA.criteria(sm)
    sm.pop('policies_curve', None)
    for pol in sm['policies'].values():
        pol.pop('curve_mean', None)
    path = out / f'accept_{source}-W{width}.json'
    path.write_text(json.dumps(sm, indent=1) + '\n', encoding='utf-8', newline='\n')
    return sm


# ---- E1 runs and cell statistics -------------------------------------------------------------------------------------
def run_e1(out: Path, tag: str, split: int, n_fam: int, n_fut: int, source: str, width: int) -> list:
    path = out / f'{tag}_{source}-W{width}.jsonl'
    if path.exists():
        return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    jobs = [(split, f, n_fut, source, width) for f in range(n_fam)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        fams = sorted(ex.map(E.run_family, jobs, chunksize=1), key=lambda r: r['fid'])
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in fams:
            f.write(json.dumps(r) + '\n')
    print(f'{tag} {source}-W{width}: {n_fam} families x {n_fut} futures, {time.time() - t0:.1f} s', flush=True)
    return fams


def cell_stats(fams: list, L: int, lam: float = 0.001) -> dict:
    sub = [dict(fid=fm['fid'], rows=fm['rows'][str(L)], match_scores=fm['match_scores'],
                twin_param_l2=fm['twin_param_l2'], readout_l2=fm['readout_l2']) for fm in fams]
    res = P1.analyze(sub, lam)
    s = res['summary']
    s['verdict'] = P1.verdict(s, DELTA).split(':')[0]
    g = np.random.default_rng(7)
    plug = np.array([r['plug_in'] for r in res['families']])
    idx = g.integers(0, len(plug), (20000, len(plug)))
    s['plug_in_boot95'] = [float(np.quantile(plug[idx].mean(1), 0.025)), float(np.quantile(plug[idx].mean(1), 0.975))]
    return s


def grid(fams: list) -> dict:
    return {str(L): {str(lam): cell_stats(fams, L, lam) for lam in (0.0, 0.001, 0.002)} for L in E.LS}


# ---- selection rules (PLAN §4.2-4.3, §5) ---------------------------------------------------------------------------
def select_cell(cells: dict) -> dict | None:
    """cells: {(source, width, L): summary at lambda 0.001}. Candidates LB > 0.01; highest reversal rate, then
    L non-zero, smaller L, width 8."""
    cand = [(k, v) for k, v in cells.items() if v['LB'] > DELTA]
    if not cand:
        return None
    (src, w, L), v = sorted(cand, key=lambda kv: (-kv[1]['reversal_rate'], kv[0][2] == 0, kv[0][2], kv[0][1] != 8))[0]
    return dict(source=src, width=w, L=L, LB=v['LB'], reversal_rate=v['reversal_rate'], plug_in=v['plug_in_mean'])


def nl_triggered(s3_cells: dict) -> bool:
    """Design §2.2: every S3 cell has a development plug-in margin below 0.01 (vacuously true without S3 cells)."""
    return all(v['plug_in_mean'] < DELTA for v in s3_cells.values())


def fallback_source(cells: dict, source: str):
    """§5 without L*: the width of `source` with the highest maximum development plug-in margin."""
    by_w = {}
    for (src, w, L), v in cells.items():
        if src == source:
            by_w[w] = max(by_w.get(w, -np.inf), v['plug_in_mean'])
    return max(by_w, key=lambda w: (by_w[w], w == 8)) if by_w else None


# ---- pipeline --------------------------------------------------------------------------------------------------------
def pipeline(out: Path):
    fz = check_freeze()
    out.mkdir(parents=True, exist_ok=True)
    log = dict(freeze_sha256=fz, started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), steps=[])

    def note(msg):
        print(msg, flush=True)
        log['steps'].append(msg)
        (out / 'pipeline_log.json').write_text(json.dumps(log, indent=1) + '\n', encoding='utf-8', newline='\n')

    learners = [('S1', 8), ('S2', 8), ('S3', 4), ('S3', 8)]
    accepted = {('S1', 8): True}
    for src, w in learners[1:]:
        acc = run_accept(out, src, w, E.SPLIT['accept'])
        accepted[(src, w)] = acc['criteria']['passed']
        note(f'acceptance {src}-W{w}: {"pass" if accepted[(src, w)] else "FAIL"} {acc["criteria"]}')
    dev, cells = {}, {}
    for src, w in learners:
        if not accepted[(src, w)]:
            continue
        dev[(src, w)] = run_e1(out, 'dev', E.SPLIT['dev'], N_DEV, F_DEV, src, w)
        for L in E.LS:
            cells[(src, w, L)] = cell_stats(dev[(src, w)], L)
    s3 = {k: v for k, v in cells.items() if k[0] == 'S3'}
    pick = select_cell(s3)
    nl_run = False
    if pick is None and nl_triggered(s3):
        nl_run = True
        note('NL fallback triggered: every S3 development cell has a plug-in margin below 0.01')
        for w in (4, 8):
            acc = run_accept(out, 'NL', w, E.SPLIT['nl_accept'])
            accepted[('NL', w)] = acc['criteria']['passed']
            note(f'acceptance NL-W{w}: {"pass" if accepted[("NL", w)] else "FAIL"} {acc["criteria"]}')
            if accepted[('NL', w)]:
                dev[('NL', w)] = run_e1(out, 'dev', E.SPLIT['dev'], N_DEV, F_DEV, 'NL', w)
                for L in E.LS:
                    cells[('NL', w, L)] = cell_stats(dev[('NL', w)], L)
        pick = select_cell({k: v for k, v in cells.items() if k[0] == 'NL'})
    note(f'L* selection: {pick}')
    if pick is not None:
        sel = (pick['source'], pick['width'])
    else:                                       # §5: S3, or NL when NL cells were scanned
        src = 'NL' if any(k[0] == 'NL' for k in cells) else 'S3'
        w = fallback_source(cells, src)
        sel = (src, w) if w is not None else None
    note(f'confirmation sources: S1-W8 and {sel}')
    (out / 'selection.json').write_text(json.dumps(dict(
        pick=pick, nl_run=nl_run, confirm_source=sel,
        dev_cells={f'{k[0]}-W{k[1]}-L{k[2]}': {x: v[x] for x in ('plug_in_mean', 'LB', 'UB', 'reversal_rate',
                                                                  'reversal_confirmed_halves', 'verdict')}
                   for k, v in cells.items()}), indent=1) + '\n', encoding='utf-8', newline='\n')
    conf = {('S1', 8): run_e1(out, 'confirm', E.SPLIT['confirm'], N_CONF, F_CONF, 'S1', 8)}
    if sel is not None:
        conf[sel] = run_e1(out, 'confirm', E.SPLIT['confirm'], N_CONF, F_CONF, *sel)
    if pick is not None:
        e2dev = run_e1(out, 'e2dev', E.SPLIT['e2dev'], N_E2DEV, F_E2DEV, *sel)
        m_hat = cell_stats(conf[sel], pick['L'])['plug_in_mean']
        cost = E2.readout_cost_units(source=sel[0], width=sel[1])
        res = E2.run_e2(e2dev, conf[sel], pick['L'], m_hat, cost['units'])
        res['cost_timing'] = cost
        (out / 'e2.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8', newline='\n')
        note(f'E2 at L*={pick["L"]}: holds={res["e2_holds"]} means={res["means"]}')
    else:
        note('no L*: E2 not run')
    analyze(out)
    log['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (out / 'pipeline_log.json').write_text(json.dumps(log, indent=1) + '\n', encoding='utf-8', newline='\n')


def analyze(out: Path) -> dict:
    res = dict(freeze_sha256=check_freeze(), dev={}, confirm={})
    for tag in ('dev', 'confirm', 'e2dev'):
        for path in sorted(out.glob(f'{tag}_*.jsonl')):
            if tag == 'e2dev':
                continue
            fams = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
            name = path.stem.split('_', 1)[1]
            res[tag][name] = dict(families=len(fams), futures=len(fams[0]['future_sha']), cells=grid(fams),
                                  twin_param_l2_median=float(np.median([f['twin_param_l2'] for f in fams])),
                                  readout_l2_median=float(np.median([f['readout_l2'] for f in fams])))
    sel = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
    res['selection'] = sel
    if (out / 'e2.json').exists():
        res['e2'] = json.loads((out / 'e2.json').read_text(encoding='utf-8'))
    # PLAN §7: the E1 positive boundary on the confirmation families
    pick = sel['pick']
    if pick is not None:
        name = f'{pick["source"]}-W{pick["width"]}'
        c = res['confirm'][name]['cells'][str(pick['L'])]['0.001']
        s1_16 = res['confirm']['S1-W8']['cells']['16']['0.001']
        sel16 = res['confirm'][name]['cells']['16']['0.001']
        res['judgment'] = dict(
            e1_positive_at_Lstar=bool(c['LB'] > DELTA and c['reversal_confirmed_halves'] > 0),
            dilution_or_s1_stops=bool(sel16['UB'] < DELTA or s1_16['UB'] < DELTA),
            e2_holds=res.get('e2', {}).get('e2_holds'))
    (out / 'a1_analysis.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8', newline='\n')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('pipeline', 'analyze', 'freeze'))
    ap.add_argument('--out', default=str(HERE / 'runs' / 'a1'))
    a = ap.parse_args()
    if a.command == 'freeze':
        if FREEZE.exists():
            sys.exit('a1_freeze.json exists')
        FREEZE.write_text(json.dumps(dict(files=freeze_files()), indent=2, sort_keys=True) + '\n', encoding='utf-8',
                          newline='\n')
        print('A1 freeze', lf_sha(FREEZE))
    elif a.command == 'pipeline':
        pipeline(Path(a.out))
    else:
        analyze(Path(a.out))


if __name__ == '__main__':
    main()
