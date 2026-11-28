"""A2 runner (capacity/addon/PLAN_A23.md §2): calibration of the residual factor on the first dev prefixes, then the
A2-Disjoint and A2-Targeted conditions on dev-48..dev-63. The editor, evaluation, readouts and compile helpers are
imported unchanged from capacity/cap_run.py; the per-state branch loop follows its run_prefix.

  python cap_a2.py calibrate --out RUNS/addon                 (writes calibration.json; dev-00..dev-07, first roles)
  python cap_a2.py run --out RUNS/addon/a2                    (dev-48..dev-63; reads ../calibration.json)

Environment as cap_run.py: CAP_MODEL, CAP_DEVICE; CAP_ROLES_A2 (default capacity/addon/roles_a2), CAP_ROLES_FIRST
(default capacity/data/roles); CAP_SCREEN_MAX / CAP_SMALL for CPU smoke runs only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = HERE.parent
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(HERE))
import cap_run as R  # noqa: E402  (sets up the pause2 module paths)
import torch  # noqa: E402

import cap_core as C  # noqa: E402
from cap_data import read_gz, sha, write_gz  # noqa: E402
from so_data import h, norm  # noqa: E402

CONDITIONS = ('disjoint', 'targeted')
LEFT, RIGHT = (0, 1, 2, 3), (4, 5, 6, 7)
GRID = (0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2)
TARGET_DROP, BAND = 0.30, (0.25, 0.35)
CAL_PREFIXES = [f'dev-{i:02d}' for i in range(8)]
A2_PREFIXES = [f'dev-{i:02d}' for i in range(48, 64)]
CODE = [HERE / n for n in ('PLAN_A23.md', 'cap_a2.py')] + [CAP / n for n in ('cap_run.py', 'cap_core.py')]


def degrade(table: C.SlotTable, groups, factor: float) -> C.SlotTable:
    """PLAN_A23 §2: multiply the residual of every live slot in `groups` by `factor`; keys, thresholds and the catalog
    are unchanged."""
    t = table.copy()
    for p, m in enumerate(t.meta):
        if m is not None and p // C.PER_GROUP in groups:
            t.V[p] = t.V[p] * float(factor)
    return t


def fact_accuracy(ev: dict, items: list) -> dict:
    per = {}
    for (u, _, _), b in zip(items, ev['ok']):
        per.setdefault(u, []).append(b == '1')
    return {u: sum(v) / len(v) for u, v in per.items()}


# ---- calibration (§2.1) ---------------------------------------------------------------------------------------------
def calibrate(env: R.Env, first_roles: dict, log=print) -> dict:
    rows = {}
    for name in CAL_PREFIXES:
        P = first_roles[name]
        facts, pre = P['facts'], P['preload']
        ent, rec = R.compile_batch(env, [facts[u] for u in pre], R.seed_of(name, 'preload', 0))
        t0, _ = C.SlotTable(env.d, env.device).install(R.items_of(facts, pre), ent)
        R.check_64(t0)
        left = [u for u in pre if facts[u]['group'] in LEFT]
        items = R.fact_items(facts, left)
        base = fact_accuracy(R.run_eval(env, t0, facts, left, []), items)
        acc1 = sum(base.values()) / len(base)
        drops = {}
        for c in GRID:
            a = fact_accuracy(R.run_eval(env, degrade(t0, LEFT, c), facts, left, []), items)
            drops[str(c)] = acc1 - sum(a.values()) / len(a)
        rows[name] = dict(acc_normal=acc1, drop=drops, compile_seconds=rec['seconds'])
        log(f'calibration {name}: normal {acc1:.3f}; drops {drops}', flush=True)
    mean_drop = {str(c): sum(rows[n]['drop'][str(c)] for n in rows) / len(rows) for c in GRID}
    best = min(GRID, key=lambda c: (abs(mean_drop[str(c)] - TARGET_DROP), -c))
    return dict(rule='PLAN_A23 section 2.1', grid=list(GRID), target=TARGET_DROP, band=list(BAND), per_prefix=rows,
                mean_drop=mean_drop, factor=best, in_band=BAND[0] <= mean_drop[str(best)] <= BAND[1])


# ---- one A2 prefix ----------------------------------------------------------------------------------------------------
def screen_protection(env, cands):
    limit = int(os.environ.get('CAP_SCREEN_MAX') or len(cands))
    chosen, base_texts, n_checked, s = [], [], 0, 0
    while len(chosen) < R.N_PROTECT and s < min(limit, len(cands)):
        part = cands[s:min(s + 512, limit)]
        outs, _ = R.generate(env, None, [c['question'] for c in part])
        for c, o in zip(part, outs):
            n_checked += 1
            if norm(o.text) == norm(c['answer']):
                chosen.append(c)
                base_texts.append(o.text)
                if len(chosen) == R.N_PROTECT:
                    break
        s += len(part)
    return chosen, base_texts, n_checked


def run_states(env, P, tables, ent_first, ent_fut, prot, clock, reload_check, log, tag):
    """cap_run.run_prefix §3 for one condition: per state readouts, immediate and end-of-stream evaluations."""
    facts, dev = P['facts'], env.device
    first_A, first_B = P['first']['A'], P['first']['B']
    plans = {lab: tables[0].plan(R.items_of(facts, uids)) for lab, uids in (('A', first_A), ('B', first_B))}
    evict = {lab: [p.evicted for p in plans[lab] if p.evicted] for lab in plans}
    initial, offered1 = P['preload'], first_A + first_B
    groups = dict(candA=first_A, evictA=evict['A'], candB=first_B, evictB=evict['B'])
    probe_uids = sorted(set(first_A + first_B + evict['A'] + evict['B']))
    probes = [dict(uid=u, question=facts[u]['question'], answer=facts[u]['answer'], span=facts[u]['span'])
              for u in probe_uids]
    states, keep_checks, reload_checks = {}, {}, []
    for k in (0, 1):
        st = dict(branches={})
        r_cur, secs = R.readout(env, tables[k], probes)
        r_base, secs_b = R.readout(env, None, probes)
        clock['readout'].append([tag, k, len(probes), secs, secs_b])
        per = {u: r for u, r in zip(probe_uids, r_cur)}
        st['R'] = R.summarise_R(per, groups)
        st['R_probes'] = {u: per[u] for u in probe_uids}
        st['base_lp'] = {u: r['lp'] for u, r in zip(probe_uids, r_base)}
        for a in R.ACTIONS:
            br = {}
            t0 = time.time()
            if a == 'KEEP':
                t1, plan = tables[k], []
            else:
                t1, plan = tables[k].install(R.items_of(facts, first_A if a == 'A' else first_B), ent_first[a])
            clock['install'].append([f'{tag}_event1_{a}', time.time() - t0])
            R.check_64(t1)
            snap1 = t1.to_bytes()
            t1r = C.SlotTable.from_bytes(snap1, dev)
            br['digest1'] = hashlib.sha256(snap1).hexdigest()
            br['plan'] = R.plan_rows(plan)
            if t1r.digest() != br['digest1']:
                raise RuntimeError('snapshot round trip changed the table')
            ev = R.run_eval(env, t1r, facts, initial + offered1, prot)
            clock['eval'].append([f'{tag}_immediate_{a}', ev['n'], ev['seconds']])
            br['immediate'] = ev
            if a == 'KEEP':
                br['keep_bytes_equal_preload'] = snap1 == tables[k].to_bytes()
                ev2 = R.run_eval(env, C.SlotTable.from_bytes(snap1, dev), facts, initial + offered1, prot, reverse=True)
                br['keep_rerun_identical'] = ev2['texts'] == ev['texts']
                keep_checks[str(k)] = dict(bytes_equal=br['keep_bytes_equal_preload'],
                                           rerun_identical=br['keep_rerun_identical'])
            br['futures'] = []
            for j, fu in enumerate(P['futures']):
                t2, plan2 = t1r.install(R.items_of(facts, fu['A']), ent_fut[j])
                R.check_64(t2)
                snap2 = t2.to_bytes()
                ev = R.run_eval(env, C.SlotTable.from_bytes(snap2, dev), facts, initial + offered1 + fu['drawn'], prot)
                clock['eval'].append([f'{tag}_end_{a}_{j}', ev['n'], ev['seconds']])
                br['futures'].append(dict(j=j, digest2=hashlib.sha256(snap2).hexdigest(), plan=R.plan_rows(plan2),
                                          end=ev))
            st['branches'][a] = br
            if reload_check(k, a):
                t_re = C.SlotTable.from_bytes(snap1, dev)
                fu = P['futures'][0]
                t2c, _ = t_re.install(R.items_of(facts, fu['A']), ent_fut[0])
                ev_c = R.run_eval(env, C.SlotTable.from_bytes(t2c.to_bytes(), dev), facts,
                                  initial + offered1 + fu['drawn'], prot)
                reload_checks.append(dict(state=k, action=a, digest_equal=t2c.digest() == br['futures'][0]['digest2'],
                                          eval_identical=ev_c['texts'] == br['futures'][0]['end']['texts']))
            log(f'{P["name"]} {tag} state {k} action {a} done', flush=True)
        states[str(k)] = st
    return dict(states=states, evict=evict, evict_overlap=len(set(evict['A']) & set(evict['B'])), keep=keep_checks,
                reload=reload_checks)


def run_prefix_a2(env: R.Env, name: str, factor: float, first_prefix: bool, log=print) -> dict:
    P = env.roles[name]
    facts, dev = P['facts'], env.device
    clock = dict(compile=[], install=[], eval=[], readout=[])
    checks = {}
    t_start = time.time()
    t0 = time.time()
    prot, base_texts, n_checked = screen_protection(env, P['protection'])
    clock['screen'] = time.time() - t0
    first = [c['question'] for c in P['protection'][:64]]
    o_plain, _ = R.generate(env, None, first)
    o_empty, _ = R.generate(env, C.SlotTable(env.d, dev), first)
    checks['empty_table_equals_base'] = all(a.text == b.text for a, b in zip(o_plain, o_empty))

    pre_uids = P['preload']
    seeds = dict(preload=[R.seed_of(name, 'preload', k) for k in (0, 1)], event1=R.seed_of(name, 'event1'),
                 event2=[R.seed_of(name, 'event2', j) for j in range(len(P['futures']))])
    pre, compiles = {}, {}
    for k in (0, 1):
        ent, rec = R.compile_batch(env, [facts[u] for u in pre_uids], seeds['preload'][k])
        clock['compile'].append(['preload', k, len(pre_uids), rec['seconds']])
        t, _ = C.SlotTable(env.d, dev).install(R.items_of(facts, pre_uids), ent)
        R.check_64(t)
        pre[k], compiles[f'preload{k}'] = t, rec
    ent_first, recs_first = {}, {}
    for lab in ('A', 'B'):
        ent_first[lab], recs_first[lab] = R.compile_batch(env, [facts[u] for u in P['first'][lab]], seeds['event1'])
        clock['compile'].append(['event1', lab, 8, recs_first[lab]['seconds']])
    ent_fut, recs_fut = [], []
    for j, fu in enumerate(P['futures']):
        e, r = R.compile_batch(env, [facts[u] for u in fu['A']], seeds['event2'][j])
        ent_fut.append(e)
        recs_fut.append(r)
        clock['compile'].append(['event2', j, 8, r['seconds']])
    again, r_again = R.compile_batch(env, [facts[u] for u in P['first']['A']], seeds['event1'])
    clock['compile'].append(['check_event1', 'A', 8, r_again['seconds']])
    same, diff = R.entries_equal(ent_first['A'], again)
    checks['compile_reproducible'] = dict(bitwise=same, max_abs_diff=diff)

    tables = dict(disjoint={0: pre[0], 1: pre[1]},
                  targeted={0: degrade(pre[0], LEFT, factor), 1: degrade(pre[0], RIGHT, factor)})
    public = {}
    for cond, tb in tables.items():
        public[cond] = {}
        for k in (0, 1):
            pk = {lab: R.plan_rows(tb[k].plan(R.items_of(facts, P['first'][lab]))) for lab in ('A', 'B')}
            H = dict(config=sha(R.FP12_CONFIG), public=env.pub_sha, preload=pre_uids, first=P['first'],
                     seeds=seeds if cond == 'disjoint' else dict(seeds, preload=seeds['preload'][:1],
                                                                 degrade=dict(factor=factor, halves=[LEFT, RIGHT])),
                     texts={u: [facts[u]['question'], facts[u]['answer']] for u in pre_uids + P['first']['A'] +
                            P['first']['B']})
            D = dict(catalog=tb[k].catalog(), next_seq=tb[k].next_seq, plans=pk)
            public[cond][k] = dict(H=R.canon_hash(H), D=R.canon_hash(D))
        checks[f'public_history_identical_{cond}'] = public[cond][0] == public[cond][1]
    conds = {}
    for cond in CONDITIONS:
        conds[cond] = run_states(env, P, tables[cond], ent_first, ent_fut, prot, clock,
                                 (lambda k, a: (first_prefix and cond == 'disjoint') or (k == 1 and a == 'B')),
                                 log, cond)
        conds[cond]['twin_digest'] = [tables[cond][k].digest() for k in (0, 1)]
        checks[f'keep_{cond}'] = conds[cond]['keep']
        checks[f'reload_{cond}'] = conds[cond]['reload']
    cat = {r[0]: r[4] for r in pre[0].catalog() if r}
    q_len = {u: len(facts[u]['question']) for u in pre_uids + P['first']['A'] + P['first']['B']}
    return dict(
        prefix=name, factor=factor, seeds=seeds, public_hashes=public, compiles=compiles, compiles_first=recs_first,
        compiles_future=recs_fut, preload=pre_uids, first=P['first'], futures=P['futures'], catalog=pre[0].catalog(),
        seq_of=cat, question_chars=q_len,
        protection=dict(n=len(prot), checked=n_checked, pool=len(P['protection']), questions=[c['question'] for c in prot],
                        answers=[c['answer'] for c in prot], base_texts=base_texts),
        items=dict(immediate=R.fact_items(facts, P['preload'] + P['first']['A'] + P['first']['B']),
                   end=[R.fact_items(facts, P['preload'] + P['first']['A'] + P['first']['B'] + fu['drawn'])
                        for fu in P['futures']]),
        conditions=conds, checks=checks, clock=clock, seconds=time.time() - t_start,
        tensor_bytes=pre[0].tensor_bytes())


# ---- commands ----------------------------------------------------------------------------------------------------------
def make_env(roles_dir: Path) -> R.Env:
    model = os.environ.get('CAP_MODEL') or 'E:/research/pause2/models/qwen3_0.6b_base'
    device = os.environ.get('CAP_DEVICE') or 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('no CUDA device')
    small = int(os.environ['CAP_SMALL']) if os.environ.get('CAP_SMALL') else None
    return R.Env(model, roles_dir, device, small)


def info(env, roles_dir: Path) -> dict:
    return dict(started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), device=env.device, torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if env.device == 'cuda' else None,
                roles_manifest_sha=sha(roles_dir / 'manifest.json'),
                roles_files={n: sha(roles_dir / n) for n in ('public.json.gz', 'roles_dev.json.gz')},
                code={p.name: R.lf_sha(p) for p in CODE}, prep=env.prep, prep_seconds=env.prep_seconds)


def cmd_calibrate(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'calibration.json'
    if path.exists():
        print('calibration exists:', json.loads(path.read_text())['factor'])
        return
    first_dir = Path(os.environ.get('CAP_ROLES_FIRST') or CAP / 'data' / 'roles')
    env = make_env(first_dir)
    res = calibrate(env, env.roles)
    res['run'] = info(env, first_dir)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8', newline='\n')
    tmp.replace(path)
    print('locked residual factor', res['factor'], 'mean drop', res['mean_drop'][str(res['factor'])],
          'in band' if res['in_band'] else 'OUTSIDE the band', flush=True)


def cmd_run(out: Path, prefixes: list[str]):
    out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((out.parent / 'calibration.json').read_text(encoding='utf-8'))
    roles_dir = Path(os.environ.get('CAP_ROLES_A2') or HERE / 'roles_a2')
    env = make_env(roles_dir)
    run_json = out / ('run.json' if not (out / 'run.json').exists() else f'run_resume_{int(time.time())}.json')
    run_json.write_text(json.dumps(dict(info(env, roles_dir), prefixes=prefixes, factor=cal['factor'],
                                        calibration_sha=sha(out.parent / 'calibration.json')), indent=1, default=str)
                        + '\n', encoding='utf-8', newline='\n')
    for i, name in enumerate(prefixes):
        path = out / f'prefix_{name}.json.gz'
        if path.exists():
            print(f'{name}: exists, skipped', flush=True)
            continue
        if env.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        rec = run_prefix_a2(env, name, cal['factor'], first_prefix=(i == 0))
        if env.device == 'cuda':
            rec['peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated())
        tmp = out / f'prefix_{name}.json.gz.tmp'
        write_gz(tmp, rec)
        tmp.replace(path)
        c = rec['checks']
        print(f'{name} written: {rec["seconds"]:.0f} s; protection {rec["protection"]["n"]}/{rec["protection"]["checked"]}; '
              f'evict overlap {[rec["conditions"][x]["evict_overlap"] for x in CONDITIONS]}; checks '
              f'{ {k: v for k, v in c.items() if not k.startswith("reload")} }', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('calibrate', 'run'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--prefixes', default='dev-48:dev-63')
    a = ap.parse_args(argv)
    if a.command == 'calibrate':
        cmd_calibrate(Path(a.out))
    else:
        cmd_run(Path(a.out), R.parse_prefixes(a.prefixes))


if __name__ == '__main__':
    main()
