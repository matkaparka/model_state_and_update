"""Validate the measured streams, then calculate paired and stream-bootstrap summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from c100_data import HERE, MIR, RUNS, checked_arrays, md, write_json
from c100_run import BLOCKS, PHASES, job_path, jobs, verify_freeze
import a4_analysis as old_a4
import a4_run as a4
import c100_core as core
import mir_analysis as ma

IDS = tuple(range(15))
QUANT = ('final_acc', 'peak_old', 'end_old', 'forgetting')
PAIRS = (
    ('ER-BN', 'ER'), ('MIR-orig', 'MIR-clean'), ('MIR-clean', 'ER'), ('MIR-orig', 'ER-BN'),
    ('MIR-orig', 'ER'), ('ER+recal', 'ER'), ('MIR-clean+recal', 'MIR-orig'),
    ('MIR-clean+recal', 'MIR-clean'), ('ER+recal', 'ER-BN'),
)
HASHES = ('param_sha256', 'replay_ids_sha256', 'memory_sha256')


def summary(values):
    return old_a4.summary(np.asarray(values, dtype=float))


def load_records(out, phase):
    sha = verify_freeze(HERE / 'freeze.json')
    info = {
        'c10': json.loads(a4.DATA_INFO['c10'].read_text(encoding='utf-8'))['arrays'],
        'c100': json.loads((out / 'data' / 'cifar100_info.json').read_text(encoding='utf-8'))['arrays'],
    }
    result = {}
    configs = {name: cfg for name, cfg, _ in PHASES[phase]}
    for name, i, arm in jobs(phase):
        path = job_path(out, name, i, arm)
        record = a4.read_json_gz(path)
        cfg = configs[name]
        if ((record['experiment'], record['stream'], record['arm']) != (name, i, arm)
                or record['freeze_sha256'] != sha or record['config'] != json.loads(json.dumps(a4.b_config_record(cfg)))
                or record['data_arrays_sha256'] != info[cfg['spec']['name']]):
            raise ValueError(f'Invalid metadata for {path.name}')
        if record['tasks'] != md.stream_tasks(cfg['spec'], record['name']):
            raise ValueError(f'Wrong classes in {path.name}')
        result.setdefault(name, {})[(i, arm)] = record['result']
    return result


def check_stream(arms, n_tasks):
    """Verify within-arm-pair equality at each task and verify the extra BN updates."""
    if any(len(result['task_end']) != n_tasks for result in arms.values()):
        raise ValueError('Incomplete task audit')
    details = []
    for t in range(n_tasks):
        er, er_bn, clean, orig = [arms[arm]['task_end'][t] for arm in a4.ARMS]
        cross = len({x['cand_ids_sha256'] for x in (er_bn, clean, orig)}) == 1
        memory = len({x['memory_sha256'] for x in (er, er_bn, clean, orig)}) == 1
        details.append(dict(er=all(er[k] == er_bn[k] for k in HASHES),
                            mir=all(clean[k] == orig[k] for k in HASHES), cand=cross, memory=memory,
                            er_buffer=(er['buffer_sha256'] == er_bn['buffer_sha256']) == (t == 0),
                            mir_buffer=(clean['buffer_sha256'] == orig['buffer_sha256']) == (t == 0),
                            update_count=er_bn['bn_updates'] - er['bn_updates']
                            == orig['bn_updates'] - clean['bn_updates']
                            and (er_bn['bn_updates'] > er['bn_updates']) == (t != 0)))
    return details


def contrast(levels, left, right, field):
    return levels[(left, field)] - levels[(right, field)]


def factorial(rows, n_tasks=None):
    checks = [] if n_tasks is not None else None
    if checks is not None:
        for i in IDS:
            checks.append(check_stream({arm: rows[(i, arm)] for arm in a4.ARMS}, n_tasks))
    by_arm = {arm: [rows[(i, arm)] for i in IDS] for arm in a4.ARMS}
    by_arm.update({f'{arm}+recal': [r['recal'] for r in by_arm[arm]] for arm in a4.RECAL_ARMS})
    values = {(arm, field): np.array([item[field] for item in metrics])
              for arm, metrics in by_arm.items() for field in QUANT}
    levels = {arm: {field: summary(values[(arm, field)]) for field in QUANT} for arm in by_arm}
    effects = {f'{left} - {right}': {field: summary(contrast(values, left, right, field)) for field in QUANT}
               for left, right in PAIRS}
    effects['interaction'] = {field: summary(contrast(values, 'MIR-orig', 'MIR-clean', field)
                                             - contrast(values, 'ER-BN', 'ER', field)) for field in QUANT}
    if checks is None:
        return dict(levels=levels, effects=effects)
    all_pass = all(all(task.values()) for stream in checks for task in stream)
    return dict(levels=levels, effects=effects, invariant_checks=checks, all_pass=all_pass)


def bn_drift(rows, clean, treated):
    """RMS running-mean displacement scaled by the reference running variance."""
    shifts = []
    for i in IDS:
        a, b = (rows[(i, arm)]['task_end'][-1]['bn'] for arm in (clean, treated))
        shifts.append(np.sqrt(np.mean(np.square(np.array(b['mean']) - a['mean']) / (np.array(a['var']) + 1e-5))))
    return summary(shifts)


def jaccard(left, right):
    if len(left) != len(right) or not left:
        raise ValueError('Different or empty replay traces')
    return np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(left, right)])


def fix(rows, clean):
    eval_rows = [rows[(i, 'MIR-eval')] for i in IDS]
    clean_rows = [clean[(i, 'MIR-clean')] for i in IDS]
    for x, y in zip(eval_rows, clean_rows):
        for u, v in zip(x['task_end'], y['task_end'], strict=True):
            if any(u[k] != v[k] for k in ('cand_ids_sha256', 'memory_sha256', 'bn_updates')):
                raise ValueError('MIR-eval and MIR-clean differ in candidate, reservoir or buffer update counts')
    return dict(
        level={q: summary([x[q] for x in eval_rows]) for q in QUANT},
        eval_minus_clean={q: summary([x[q] - y[q] for x, y in zip(eval_rows, clean_rows)]) for q in QUANT},
        top10_jaccard=summary([jaccard(x['picks'], y['picks']) for x, y in zip(eval_rows, clean_rows)]))


def menu_bound(checkpoint):
    means = np.array([[np.mean([score['main'] for score in action]) for action in state]
                      for state in checkpoint['window']])
    return float(np.ptp(means[0] - means[1]) / 4)


def single_forks(streams):
    rows = []
    for stream in streams:
        v = [ma.checkpoint_values(c) | dict(menu_bound=menu_bound(c)) for c in stream]
        rows.append({key: float(np.mean([item[key] for item in v]))
                     for key in v[0] if isinstance(v[0][key], (int, float, np.floating))})
    return dict(checkpoints=sum(map(len, streams)), nonidentical=sum(not c['identical'] for s in streams for c in s),
                stats={key: summary([row[key] for row in rows]) for key in rows[0]})


def block_stats(streams, reads):
    contrasts = [('own', 'random'), ('own', 'swap'), ('public', 'own'), ('swap', 'random')]
    values = {}
    for read_index, read in enumerate(reads):
        values[str(read)] = {}
        for key in ('old', 'cur', 'main'):
            for a, b in contrasts:
                streams_diff = [np.mean([f['scores'][a][s][read_index][key] - f['scores'][b][s][read_index][key]
                                         for c in stream for f in c['futures'] for s in range(2)])
                                for stream in streams]
                values[str(read)][f'{key}:{a}-{b}'] = summary(streams_diff)
    balance = {}
    for q in ('entropy', 'class_coverage'):
        own = [np.mean([v[q] for c in stream for f in c['futures'] for v in f['coverage']['own']])
               for stream in streams]
        public = [np.mean([f['coverage']['public'][q] for c in stream for f in c['futures']])
                  for stream in streams]
        uniform = [np.mean([f['coverage']['random'][q] for c in stream for f in c['futures']])
                   for stream in streams]
        balance[q] = dict(own=summary(own), public=summary(public), uniform=summary(uniform),
                          public_minus_own=summary(np.subtract(public, own)))
    return dict(reads=values, balance=balance, checkpoints=sum(map(len, streams)),
                disagreement=summary([np.mean([c['twin_disagreement'] for c in s]) for s in streams]),
                jaccard=summary([np.mean([v for c in s for f in c['futures'] for v in f['own_jaccard']])
                                 for s in streams]))


def c10_blocks(out):
    raw = checked_arrays(out / 'data' / 'cifar10.npz', a4.DATA_INFO['c10'])
    cfg = a4.A4B
    labels = raw['y_train']
    by_class = md.split_by_class(cfg['spec'], labels)['by_class']
    result = []
    source = MIR / 'runs' / 'addon_a4' / 'a4b_c10'
    for i in IDS:
        record = a4.read_json_gz(a4.job_path(source, 'a4b', i))
        tasks, stream = record['tasks'], record['name']
        order = md.stream_order(cfg['spec'], stream, md.task_train(by_class, tasks), cfg['batch'])
        result.append(core.block_coverage(cfg, labels, order, tasks, stream, record['checkpoints']))
    return result


def make_numbers(out):
    rec = {}
    for phase in PHASES:
        rec.update(load_records(out, phase))
    main = factorial(rec['main'], 20)
    m1, m2 = factorial(rec['m1'], 20), factorial(rec['m2'], 10)
    if not all(x['all_pass'] for x in (main, m1, m2)):
        raise ValueError('At least one recorded equality or buffer-change check failed')
    base_hash = all(rec['forks'][(i, 'forks')]['base']['task_end'] == rec['main'][(i, 'MIR-orig')]['task_end']
                    for i in IDS)
    if not base_hash:
        raise ValueError('CIFAR-100 fork base differs from the main MIR trajectory')
    previous = {}
    for ds, run in (('c10', 'c10_dev1'), ('mini', 'mini_confirm')):
        old = old_a4.load_a4a(MIR / 'runs' / 'addon_a4' / f'a4a_{ds}', ds)
        if not old_a4.a4a_checks(old)['all_pass']:
            raise ValueError(f'Frozen {ds} comparison failed')
        previous[ds] = dict(full=factorial({k: x['result'] for k, x in old.items()}),
                            single=single_forks([r['forks'] for r in ma.load(MIR / 'runs' / run)]))
    streams = [rec['forks'][(i, 'forks')] for i in IDS]
    drift = {name: {f'{b} - {a}': bn_drift(rec[name], a, b)
                    for a, b in (('ER', 'ER-BN'), ('MIR-clean', 'MIR-orig'))}
             for name in ('main', 'm1', 'm2')}
    for cfg in ('m1', 'm2'):
        for name in ('ER-BN - ER', 'MIR-orig - MIR-clean'):
            for q in QUANT:
                variant = (m1 if cfg == 'm1' else m2)['effects'][name][q]['per_stream']
                reference = main['effects'][name][q]['per_stream']
                (m1 if cfg == 'm1' else m2).setdefault('paired_vs_main', {}).setdefault(name, {})[q] = summary(
                    np.subtract(variant, reference))
    c10_block_data = c10_blocks(out)
    previous['c10']['block'] = block_stats(c10_block_data, BLOCKS['reads'])
    return dict(all_pass=True, streams=15, previous=previous, main=main, m1=m1, m2=m2, drift=drift,
                fix={'c10': fix(rec['fix_c10'], rec['fix_c10']), 'c100': fix(rec['fix_c100'], rec['main'])},
                single=single_forks([s['single'] for s in streams]),
                block=block_stats([s['blocks'] for s in streams], BLOCKS['reads']))


def write_report(path, numbers):
    def pp(s):
        lo, hi = s['t95']
        return f"{100*s['mean']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"

    lines = ['# Split CIFAR-100 experiment verification', '',
             'Each estimate uses 15 independent streams. Effects are differences in percentage points unless stated.',
             'The four factorial arms passed the task-end parameter, replay, candidate and reservoir checks.',
             'The retained-write arms had distinct normalization buffers after replay began.',
             'The fork base matched the main MIR trajectory at all task endpoints.', '',
             '| Metric | Main | Smaller menu and three updates | Ten classes per task |',
             '|---|---:|---:|---:|']
    for label in [f'{a} - {b}' for a, b in PAIRS] + ['interaction']:
        vals = [pp(numbers[k]['effects'][label]['final_acc']) for k in ('main', 'm1', 'm2')]
        lines.append(f'| {label} | ' + ' | '.join(vals) + ' |')
    lines.extend(['', f"Single decision checkpoints: {numbers['single']['checkpoints']}.",
                  f"Policy block checkpoints: {numbers['block']['checkpoints']}.", '',
                  'The JSON file contains the full set of estimates, interval endpoints and per-stream checks.', ''])
    path.write_text('\n'.join(lines), encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS)
    parser.add_argument('--report', type=Path, default=HERE / 'REPORT_C100.md')
    args = parser.parse_args()
    numbers = make_numbers(args.out)
    write_json(args.out / 'numbers.json', numbers)
    write_report(args.report, numbers)
    print(f"all_pass={numbers['all_pass']}")


if __name__ == '__main__':
    main()
