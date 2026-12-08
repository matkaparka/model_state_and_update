"""Reproduce the paired shuffled-recalibration and GroupNorm learning-rate results."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from fix_run import ADDON, MIR, PHASES, RUNS, job_path, jobs, validate_job, verify_all
from release_hashes import record_checksums

ADDON_RUN = ADDON / 'runs' if (ADDON / 'runs').is_dir() else MIR / 'runs/rev_addon'
sys.path.insert(0, str(ADDON))
from rev_analysis import (METRICS, STATE, STREAMS, bn_rms_displacement, closure, describe, same_bits, summary)


MEMORY_PHASES = {'200': 'mem_200', '500': 'mem_500', '1000': 'mom_c10', '2000': 'mem_2000'}
RATES = {'0.01': '001', '0.03': '003', '0.05': '005', '0.1': None}
ARMS = ('ER', 'MIR-clean')
GN_ARMS = ('ER', 'MIR')
CHECKPOINT_HASHES = (*STATE, 'buffer_sha256')


def read_job(path):
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        return json.load(file)


def inventory(out, *, verify=True):
    if verify:
        verify_all()
    expected = {job_path(out, *job).relative_to(out).as_posix(): job for job in jobs('all')}
    if len(expected) != 330:
        raise ValueError('Expected eleven phases of 30 jobs')
    local = {p.relative_to(out).as_posix() for p in out.glob('*/stream_*.json.gz')}
    manifest = record_checksums('rev_fix') if verify else {}
    if local != set(expected) or (verify and set(manifest) != local):
        raise ValueError(f'Expected 330 verified outputs, found {len(local)} files and {len(manifest)} published checksums')
    records = {phase: {} for phase in PHASES}
    for rel, (phase, index, arm) in expected.items():
        path = out / rel
        if verify:
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[rel]:
                raise ValueError(f'SHA-256 mismatch: {rel}')
            record = validate_job(path, phase, index, arm)
        else:
            record = read_job(path)
        records[phase][index, arm] = record
    return records


def historical_addon(dataset, capacity, index, arm):
    if dataset == 'c10':
        folder = MEMORY_PHASES[capacity]
        bundle = 'ER-bundle' if arm == 'ER' else 'MIR-bundle'
    else:
        folder, bundle = 'oracle_c100', arm
    return read_job(ADDON_RUN / folder / f'stream_{index:02d}_{bundle}.json.gz')


def historical_c100(index, arm):
    return read_job(MIR / 'runs/c100_neurocom/main' / f'stream_{index:02d}_{arm}.json.gz')


def state_equal(a, b, keys):
    return all(x[key] == y[key] for x, y in zip(a['task_end'], b['task_end'], strict=True) for key in keys)


def metrics_equal(a, b):
    return all(same_bits(a[key], b[key]) for key in (*METRICS, 'acc_matrix', 'final_per_class'))


def state_keys(arm, dataset):
    # The first addon records hypothetical candidate IDs for the packed CIFAR-10 ER arm.
    if arm == 'ER' and dataset == 'c10':
        return tuple(key for key in CHECKPOINT_HASHES if key != 'cand_ids_sha256')
    return CHECKPOINT_HASHES


def endpoint(result):
    return result['task_end'][-1]['bn']


def rms(a, b):
    return bn_rms_displacement(endpoint(a), endpoint(b))


def seen_condition(rows, dataset, capacity):
    labels = {}
    distance = {}
    checks = []
    momentum_distance = {}
    for i in STREAMS:
        paired = [rows[i, arm] for arm in ARMS]
        if (paired[0]['name'], paired[0]['tasks']) != (paired[1]['name'], paired[1]['tasks']):
            raise ValueError(f'Unpaired {dataset} stream {i}')
        for arm, rec in zip(ARMS, paired, strict=True):
            orig = historical_addon(dataset, capacity, i, arm)
            old, new = (x['result']['variants'] for x in (orig, rec))
            seq, shuf = new['seen_recal_seq'], new['seen_recal_shuf']
            old_seq = old['seen_recal']
            keys = state_keys(arm, dataset)
            pair_checks = dict(
                identity=rec['name'] == orig['name'] and rec['tasks'] == orig['tasks'],
                raw=metrics_equal(new['raw'], old['m01_nowrite']) and state_equal(new['raw'], old['m01_nowrite'], keys),
                memory=metrics_equal(new['mem_recal'], old['mem_recal']) and state_equal(new['mem_recal'], old['mem_recal'], keys),
                sequence=(same_bits(seq['acc_row'], old_seq['acc_matrix'][-1])
                          and same_bits(seq['final_per_class'], old_seq['final_per_class'])
                          and same_bits(seq['final_acc'], old_seq['final_acc'])
                          and all(seq['task_end'][-1][k] == old_seq['task_end'][-1][k] for k in keys)),
                shuf_same_trajectory=state_equal(shuf, new['raw'], STATE),
                restored=rec['result']['restored'] is True,
            )
            writer_name = 'ER-BN' if arm == 'ER' else 'MIR-orig'
            if dataset == 'c100':
                main = historical_c100(i, arm)['result']
                pair_checks.update(main_raw=metrics_equal(new['raw'], main) and state_equal(new['raw'], main, keys),
                                   main_memory=metrics_equal(new['mem_recal'], main['recal']))
                writer = historical_c100(i, writer_name)['result']
            else:
                writer = old['m01_write']
            pair_checks['writer_params'] = state_equal(new['raw'], writer, ('param_sha256', 'memory_sha256', 'replay_ids_sha256'))
            checks.append(dict(stream=i, arm=arm, **pair_checks))
            named = {arm: new['raw'], f'{arm}+mem_recal': new['mem_recal'],
                     f'{arm}+seen_recal_shuf': shuf, f'{arm}+seen_recal_seq': seq, writer_name: writer}
            for label, result in named.items():
                labels.setdefault(label, []).append(result)
                if result is not shuf:
                    distance.setdefault(f'{label} vs {arm}+seen_recal_shuf', []).append(rms(result, shuf))
            if dataset == 'c10' and capacity == '1000':
                for tag in ('m001', 'cma'):
                    series = momentum_distance.setdefault(tag, {})
                    for label, result in ((arm, old[f'{tag}_nowrite']), (writer_name, old[f'{tag}_write']),
                                          (f'{arm}+mem_recal', new['mem_recal'])):
                        series.setdefault(f'{label} vs {arm}+seen_recal_shuf', []).append(rms(result, shuf))
        first, second = [rec['result']['variants']['seen_recal_shuf']['task_end'] for rec in paired]
        checks[-1]['paired_shuffled_ids'] = all(a['calibration']['ids_sha256'] == b['calibration']['ids_sha256']
                                               for a, b in zip(first, second, strict=True))

    # The sequential arm has terminal accuracy only. Keep the other metrics on the
    # full task-by-task trajectories and report the sequential comparison on accuracy.
    full = {key: values for key, values in labels.items() if not key.endswith('+seen_recal_seq')}
    contrasts = [(f'{arm}+{left}', f'{arm}+{right}' if right else arm) for arm in ARMS
                 for left, right in (('mem_recal', 'seen_recal_shuf'), ('seen_recal_shuf', None), ('mem_recal', None))]
    stats = describe(full, contrasts)
    for arm in ARMS:
        seq, shuf = (f'{arm}+{x}' for x in ('seen_recal_seq', 'seen_recal_shuf'))
        stats['levels'][seq] = {'final_acc': summary([x['final_acc'] for x in labels[seq]])}
        stats['effects'][f'{shuf} - {seq}'] = {'final_acc': summary([
            a['final_acc'] - b['final_acc'] for a, b in zip(labels[shuf], labels[seq], strict=True)])}
    stats['bn_rms_vs_shuf'] = {key: summary(values) for key, values in distance.items()}
    normalized = {key.replace('+seen_recal_shuf', '+seen_recal'): values for key, values in full.items()}
    stats['gain_closure'] = {arm: closure(normalized, arm) for arm in ARMS}
    return stats, checks, {tag: {key: summary(values) for key, values in group.items()}
                           for tag, group in momentum_distance.items()}


def gn_condition(records, dataset):
    rates, checks = {}, []
    for rate, key in RATES.items():
        arms = {f'GN-{arm}': [] for arm in GN_ARMS}
        for i in STREAMS:
            archived = [read_job(ADDON_RUN / f'gn_{dataset}' / f'stream_{i:02d}_{a}.json.gz') for a in GN_ARMS]
            pair = archived if key is None else [records[f'gn_{dataset}_lr_{key}'][i, a] for a in GN_ARMS]
            for arm, rec in zip(GN_ARMS, pair, strict=True):
                arms[f'GN-{arm}'].append(rec['result'])
            er, mir = (r['result']['task_end'] for r in pair)
            checks.append(dict(stream=i, rate=rate, paired=all(r['name'] == old['name'] and r['tasks'] == old['tasks']
                                                            for r, old in zip(pair, archived, strict=True)),
                               zero_bn=all(row['bn_updates'] == 0 for row in [*er, *mir]),
                               reservoir_equal=all(a['memory_sha256'] == b['memory_sha256'] for a, b in zip(er, mir, strict=True)),
                               same_until_replay=all(er[0][k] == mir[0][k] for k in STATE)))
        rates[rate] = describe(arms, (('GN-MIR', 'GN-ER'),))
    best = max(rates, key=lambda rate: rates[rate]['levels']['GN-ER']['final_acc']['mean'])
    return dict(best_lr=best, selection_rule='Highest mean GN-ER final accuracy on the four-point grid', rates=rates), checks


def make_numbers(out=RUNS, *, verify=True):
    out = Path(out)
    records = inventory(out, verify=verify)
    seen, gn, checks = {'c10': {}, 'c100': {}}, {}, {}
    momentum_rms = {}
    for dataset, capacities in (('c10', MEMORY_PHASES), ('c100', ('5000',))):
        for capacity in capacities:
            phase = f'seen_c10_mem_{capacity}' if dataset == 'c10' else 'seen_c100'
            seen[dataset][capacity], checks[phase], additional = seen_condition(records[phase], dataset, capacity)
            momentum_rms.update(additional)
        gn[dataset], checks[f'gn_{dataset}'] = gn_condition(records, dataset)
    passed = all(value for rows in checks.values() for row in rows
                 for key, value in row.items() if key not in ('stream', 'arm', 'rate'))
    result = dict(jobs=sum(len(group) for group in records.values()), streams=len(STREAMS), df=len(STREAMS) - 1,
                  all_pass=bool(passed), seen=seen, gn=gn, momentum_rms_vs_shuf=momentum_rms,
                  invariant_checks=checks)
    return result


def report(numbers):
    lines = ['# Shuffled full-stream recalibration and GroupNorm learning rates', '',
             f"Validated {numbers['jobs']} jobs on {numbers['streams']} paired streams. Invariants: {numbers['all_pass']}.",
             '', '## GroupNorm learning-rate grid', '',
             '| Dataset | Learning rate | GN-ER (%) | GN-MIR (%) | MIR minus ER (pp, paired 95% t interval) |',
             '|---|---:|---:|---:|---:|']
    for dataset, result in numbers['gn'].items():
        for rate, row in result['rates'].items():
            values = [row['levels'][f'GN-{arm}']['final_acc']['mean'] * 100 for arm in GN_ARMS]
            gap = row['effects']['GN-MIR - GN-ER']['final_acc']
            lo, hi = (100 * x for x in gap['t95'])
            flag = ' (selected)' if rate == result['best_lr'] else ''
            lines.append(f"| {dataset} | {rate}{flag} | {values[0]:.2f} | {values[1]:.2f} | {100 * gap['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(['', '## Recalibration in deterministically paired streams', '',
                  '| Dataset | Capacity | Arm | Shuffled minus sequential (pp) | Memory minus shuffled (pp) |',
                  '|---|---:|---|---:|---:|'])
    for dataset, capacities in numbers['seen'].items():
        for capacity, row in capacities.items():
            for arm in ARMS:
                a, b = (row['effects'][f'{arm}+{left} - {arm}+{right}']['final_acc']['mean'] * 100
                        for left, right in (('seen_recal_shuf', 'seen_recal_seq'), ('mem_recal', 'seen_recal_shuf')))
                lines.append(f'| {dataset} | {capacity} | {arm} | {a:+.2f} | {b:+.2f} |')
    lines.extend(['', 'The JSON records effect intervals, terminal BN distances, closure ratios, and per-stream checks.', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS)
    args = parser.parse_args()
    result = make_numbers(args.out)
    for name, contents in (('numbers_rev_fix.json', json.dumps(result, indent=2, allow_nan=False) + '\n'),
                           ('REPORT_REV_FIX.md', report(result))):
        path = args.out / name
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(contents, encoding='utf-8', newline='\n')
        tmp.replace(path)
    print(f"jobs={result['jobs']} all_pass={result['all_pass']}")
    return 0 if result['all_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
