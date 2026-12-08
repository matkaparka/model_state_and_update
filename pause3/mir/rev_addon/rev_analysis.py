"""Validate and aggregate the 210 published revision jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t

from rev_run import MIR, PHASES, RUNS, job_path, jobs, validate_job, verify_all
from rev_core import bn_rms_displacement

import a4_analysis
import a4_run
import c100_analysis
from release_hashes import record_checksums
from scripts.reproduce_neuro import verify_science


STREAMS = tuple(range(15))
METRICS = ('final_acc', 'peak_old', 'end_old', 'forgetting')
MOMENTA = ('m01', 'm001', 'cma')
STATE = ('param_sha256', 'replay_ids_sha256', 'memory_sha256', 'cand_ids_sha256')
EMPTY = hashlib.sha256(b'').hexdigest()
MEMORY_PHASES = {200: 'mem_200', 500: 'mem_500', 1000: 'mom_c10', 2000: 'mem_2000'}
WRITE = (('ER-BN', 'ER'), ('MIR-orig', 'MIR-clean'))
RETRIEVAL = (('MIR-clean', 'ER'), ('MIR-orig', 'ER-BN'))
MEMORY = (('ER+mem_recal', 'ER'), ('MIR-clean+mem_recal', 'MIR-orig'))
ORACLE = (
    ('ER+seen_recal', 'ER'), ('ER+mem_recal', 'ER+seen_recal'),
    ('MIR-clean+seen_recal', 'MIR-clean'), ('MIR-clean+mem_recal', 'MIR-clean+seen_recal'),
)
BASE_ARMS = ('ER', 'MIR-clean')


def summary(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(STREAMS),) or not np.isfinite(values).all():
        raise ValueError('A paired estimate requires 15 finite stream-level values')
    n = len(values)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    se = float(sd / np.sqrt(n))
    radius = float(student_t.ppf(.975, n - 1) * se)
    return dict(n=n, df=n - 1, mean=mean, sd=sd, se=se, t95=[mean - radius, mean + radius],
                n_positive=int(np.count_nonzero(values > 0)), per_stream=values.tolist())


def load_records(out):
    verify_all()
    index = {job_path(out, *job).relative_to(out).as_posix(): job for job in jobs('all')}
    available = {path.relative_to(out).as_posix() for phase in PHASES
                 for path in (out / phase).glob('stream_*.json.gz')}
    if len(index) != 210 or available != set(index):
        raise ValueError(f'Expected 210 jobs, found {len(available)}. '
                         f'Missing: {sorted(set(index) - available)[:8]}. '
                         f'Unexpected: {sorted(available - set(index))[:8]}.')
    manifest = record_checksums('rev_addon')
    if set(manifest) != set(index):
        raise ValueError('Published checksum manifest does not identify the same 210 jobs')
    records = {phase: {} for phase in PHASES}
    for relative, (phase, stream, arm) in index.items():
        path = out / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[relative]:
            raise ValueError(f'Published SHA-256 mismatch: {relative}')
        record = validate_job(path, phase, stream, arm)
        result = record['result']
        for item in result.get('variants', {'raw': result}).values():
            accuracy = a4_run.acc_summary(np.asarray(item['acc_matrix'], dtype=float))
            if any(item[field] != accuracy[field] for field in METRICS):
                raise ValueError(f'Accuracy summary disagrees with the accuracy matrix in {relative}')
        records[phase][stream, arm] = record
    return records


def values(arms, label, field):
    return np.array([r[field] for r in arms[label]], dtype=float)


def contrast(arms, left, right, field):
    return values(arms, left, field) - values(arms, right, field)


def describe(arms, pairs):
    return dict(
        levels={arm: {q: summary(values(arms, arm, q)) for q in METRICS} for arm in arms},
        effects={f'{left} - {right}': {q: summary(contrast(arms, left, right, q)) for q in METRICS}
                 for left, right in pairs},
    )


def bundle_arms(rows, phase, momentum='m01'):
    er, mir = PHASES[phase][1]
    selectors = {
        'ER': (er, f'{momentum}_nowrite'), 'MIR-clean': (mir, f'{momentum}_nowrite'),
        'ER+mem_recal': (er, 'mem_recal'), 'MIR-clean+mem_recal': (mir, 'mem_recal'),
        'ER+seen_recal': (er, 'seen_recal'), 'MIR-clean+seen_recal': (mir, 'seen_recal'),
    }
    if phase != 'oracle_c100':
        selectors.update({'ER-BN': (er, f'{momentum}_write'), 'MIR-orig': (mir, f'{momentum}_write')})
    return {label: [rows[i, arm]['result']['variants'][variant] for i in STREAMS]
            for label, (arm, variant) in selectors.items()}


def archive_arms(rows):
    out = {arm: [rows[i, arm] for i in STREAMS] for arm in a4_run.ARMS}
    out.update({f'{arm}+mem_recal': [r['recal'] for r in out[arm]] for arm in a4_run.RECAL_ARMS})
    return out


def displacements(arms):
    """Use the all-seen reference variance for each matched stream."""
    terminal = {key: [row['task_end'][-1]['bn'] for row in rows] for key, rows in arms.items()}
    result = {}
    for base, written in (('ER', 'ER-BN'), ('MIR-clean', 'MIR-orig')):
        ref = f'{base}+seen_recal'
        for label in (base, written, f'{base}+mem_recal'):
            if label in terminal:
                result[f'{label} vs {ref}'] = summary([
                    bn_rms_displacement(a, b) for a, b in zip(terminal[label], terminal[ref], strict=True)
                ])
    return result


def gn_summary(rows, baseline):
    arms = {f'GN-{arm}': [rows[i, arm]['result'] for i in STREAMS] for arm in ('ER', 'MIR')}
    arms.update({f'BN-{arm}': recs for arm, recs in baseline.items()})
    pair = ('GN-MIR', 'GN-ER')
    contrasts = [pair, ('GN-ER', 'BN-ER'), ('GN-ER', 'BN-ER+mem_recal')]
    contrasts.extend(('GN-MIR', f'BN-{arm}') for arm in ('MIR-clean', 'MIR-orig', 'MIR-clean+mem_recal'))
    result = describe(arms, contrasts)
    bn_pairs = (('BN-MIR-clean', 'BN-ER'), ('BN-MIR-orig', 'BN-ER'), ('BN-MIR-orig', 'BN-ER-BN'),
                ('BN-MIR-clean+mem_recal', 'BN-ER+mem_recal'))
    result['retrieval_gap_change'] = {
        f'(GN-MIR - GN-ER) - ({left} - {right})': {
            q: summary(contrast(arms, *pair, q) - contrast(arms, left, right, q)) for q in METRICS
        }
        for left, right in bn_pairs
    }
    return result


def moment_summary(rows):
    result = {}
    baseline = bundle_arms(rows, 'mom_c10')
    for momentum in MOMENTA:
        arms = bundle_arms(rows, 'mom_c10', momentum)
        result[momentum] = describe(arms, (*WRITE, *ORACLE))
        result[momentum]['bn_rms_vs_seen_recal'] = displacements(arms)
        if momentum != 'm01':
            result[momentum]['write_effect_vs_m01'] = {
                f'{left} - {right}': {
                    q: summary(contrast(arms, left, right, q) - contrast(baseline, left, right, q)) for q in METRICS
                }
                for left, right in WRITE
            }
    return result


def closure(arms, base):
    numerator = contrast(arms, f'{base}+mem_recal', base, 'final_acc')
    denominator = contrast(arms, f'{base}+seen_recal', base, 'final_acc')
    num, den = numerator.mean(), denominator.mean()
    ratio = float(num / den) if den != 0 else None
    # Fieller's interval uses the paired covariance and can be unbounded.
    critical = student_t.ppf(.975, len(STREAMS) - 1) ** 2 / len(STREAMS)
    var_num, covariance, _, var_den = np.cov(numerator, denominator, ddof=1).ravel()
    a = den ** 2 - critical * var_den
    b = -2 * (num * den - critical * covariance)
    c = num ** 2 - critical * var_num
    determinant = b ** 2 - 4 * a * c
    interval = ([float((-b - np.sqrt(determinant)) / (2 * a)),
                 float((-b + np.sqrt(determinant)) / (2 * a))]
                if a > 0 and determinant >= 0 else None)
    return dict(fraction=ratio, fieller_t95=interval, memory_gain=summary(numerator),
                all_seen_gain=summary(denominator))


def check_gn(rows, legacy):
    details = []
    for i in STREAMS:
        er, mir = [rows[i, arm]['result']['task_end'] for arm in ('ER', 'MIR')]
        historic = legacy[i, 'ER']
        for task, (a, b) in enumerate(zip(er, mir, strict=True)):
            previous = historic['task_end'][task] if 'task_end' in historic else (
                historic if task == len(er) - 1 else None)
            details.append(dict(
                stream=i, task=task,
                no_buffers=all(x['buffer_sha256'] == EMPTY and x['bn_updates'] == 0 for x in (a, b)),
                paired_memory=a['memory_sha256'] == b['memory_sha256'],
                same_historical_memory=previous is None or a['memory_sha256'] == previous['memory_sha256'],
                same_before_replay=task > 0 or all(a[key] == b[key] for key in STATE),
                er_candidates_empty=a['cand_ids_sha256'] == EMPTY,
                mir_candidates_present=(b['cand_ids_sha256'] != EMPTY) == (task > 0),
            ))
    return details


def finite_bn_state(task):
    mean, var = (np.asarray(task['bn'][key], dtype=float) for key in ('mean', 'var'))
    return bool(mean.ndim == 1 and mean.size > 0 and mean.shape == var.shape and
                np.isfinite(mean).all() and np.isfinite(var).all() and (var >= 0).all())


def check_bundles(rows, phase):
    details = []
    cfg, arms = PHASES[phase]
    batches = 237 if cfg['set'] == 'c100' else 950
    for i in STREAMS:
        er, mir = [rows[i, arm]['result'] for arm in arms]
        for task in range(len(rows[i, arms[0]]['tasks'])):
            states_by_arm = [{key: item['task_end'][task] for key, item in bundle['variants'].items()}
                             for bundle in (er, mir)]
            a, b = [states['m01_nowrite'] for states in states_by_arm]
            base_updates = (2 * task + 1) * batches * cfg['updates']
            cand_updates = task * batches * cfg['updates']
            n_seen = (task + 1) * batches * cfg['batch']
            recal_updates = {label: (n + cfg['recal_batch'] - 1) // cfg['recal_batch']
                             for label, n in (('mem_recal', min(n_seen, cfg['mem'])), ('seen_recal', n_seen))}
            r4 = phase == 'oracle_c100'
            checks = dict(
                stream=i, task=task,
                all_restored=er['restored'] is True and mir['restored'] is True,
                same_before_replay=task > 0 or all(a[key] == b[key] for key in STATE),
                same_reservoir=a['memory_sha256'] == b['memory_sha256'],
                candidate_traces=((a['cand_ids_sha256'] == EMPTY and
                                   (b['cand_ids_sha256'] != EMPTY) == (task > 0)) if r4 else
                                  a['cand_ids_sha256'] == b['cand_ids_sha256']),
            )
            for arm, states in zip(arms, states_by_arm, strict=True):
                base = states['m01_nowrite']
                checks[f'{arm}_state_hashes'] = all(
                    item[key] == base[key] for item in states.values() for key in STATE)
                checks[f'{arm}_finite_bn'] = all(finite_bn_state(item) for item in states.values())
                checks[f'{arm}_update_counts'] = all(
                    item['bn_updates'] == recal_updates.get(name, base_updates + (cand_updates if name.endswith('_write') else 0))
                    for name, item in states.items())
                checks[f'{arm}_write_buffer_hashes'] = all(
                    (item['buffer_sha256'] == states[name.replace('_write', '_nowrite')]['buffer_sha256']) == (task == 0)
                    for name, item in states.items() if name.endswith('_write'))
            details.append(checks)
    return details

def fingerprints(result, field):
    if 'task_end' in result:
        return [task[field] for task in result['task_end']]
    return result[field]


def same_bits(a, b):
    a, b = (np.asarray(x, dtype='<f8') for x in (a, b))
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def reproduction(new, old, historical, current):
    conditions, environments = {}, []
    for key, a in current.items():
        b = historical[key]
        if a['name'] != b['name'] or a['tasks'] != b['tasks']:
            raise ValueError(f'Historical stream or class order mismatch: {key}')
        environments.append(dict(
            stream=key[0], arm=key[1],
            new=a['env'], archived=b['env'],
            same_stack=all(a['env'].get(k) == b['env'].get(k) for k in ('torch', 'cuda', 'device')),
        ))
    for label in (name for name in new if name in old):
        arm, _, recal = label.partition('+')
        comparisons = []
        for i, ours in enumerate(new[label]):
            raw, target = old[arm][i], old[label][i]
            params = [t for t, (x, y) in enumerate(zip(
                fingerprints(ours, 'param_sha256'), fingerprints(raw, 'param_sha256'), strict=True
            )) if x != y]
            # The archived recalibrated metrics refer to the same parameter snapshots.
            # The historical records did not retain post-recalibration buffer hashes.
            buffers = None if recal else [t for t, (x, y) in enumerate(zip(
                fingerprints(ours, 'buffer_sha256'), fingerprints(raw, 'buffer_sha256'), strict=True
            )) if x != y]
            matrix = same_bits(ours['acc_matrix'], target['acc_matrix'])
            final = same_bits(ours['final_acc'], target['final_acc'])
            comparisons.append(dict(
                stream=i, param_sha256=not params, param_mismatch_tasks=params,
                buffer_sha256=None if buffers is None else not buffers, buffer_mismatch_tasks=buffers,
                acc_matrix=matrix, final_acc=final,
                max_abs_acc_matrix_difference=float(np.max(np.abs(
                    np.subtract(ours['acc_matrix'], target['acc_matrix'])))),
                absolute_final_acc_difference=abs(ours['final_acc'] - target['final_acc']),
                all_available_exact=not params and not buffers and matrix and final,
            ))
        conditions[label] = dict(
            compared=len(STREAMS), exact_streams=sum(r['all_available_exact'] for r in comparisons),
            parameter_exact_streams=sum(r['param_sha256'] for r in comparisons),
            buffer_available_streams=sum(r['buffer_sha256'] is not None for r in comparisons),
            buffer_exact_streams=sum(r['buffer_sha256'] is True for r in comparisons),
            accuracy_matrix_exact_streams=sum(r['acc_matrix'] for r in comparisons),
            max_abs_acc_matrix_difference=max(r['max_abs_acc_matrix_difference'] for r in comparisons),
            metric_shifts={q: summary(values(new, label, q) - values(old, label, q)) for q in METRICS},
            per_stream=comparisons,
        )
    return dict(conditions=conditions, environment=environments,
                all_available_exact=all(row['exact_streams'] == len(STREAMS) for row in conditions.values()),
                environment_all_same=all(row['same_stack'] for row in environments))


def interval_direction(bounds):
    lo, hi = bounds
    if lo > 0:
        return 'positive'
    if hi < 0:
        return 'negative'
    return 'includes_zero'


def paired_reproduction(new, old, pairs):
    result = {}
    for left, right in pairs:
        checks = {}
        for q in METRICS:
            a, b = contrast(new, left, right, q), contrast(old, left, right, q)
            x, y = summary(a), summary(b)
            checks[q] = dict(new=x, archived=y, difference=summary(a - b),
                             mean_direction_agrees=bool(np.sign(x['mean']) == np.sign(y['mean'])),
                             interval_direction_agrees=interval_direction(x['t95']) == interval_direction(y['t95']))
        result[f'{left} - {right}'] = checks
    return result


def make_numbers(out):
    records = load_records(out)
    old10_records = a4_analysis.load_a4a(MIR / 'runs' / 'addon_a4' / 'a4a_c10', 'c10')
    c100_dir = MIR / 'runs' / 'c100_neurocom'
    with patch.object(c100_analysis, 'verify_freeze', verify_science):
        old100 = c100_analysis.load_records(c100_dir, 'main')['main']
    old100_records = {(i, arm): a4_run.read_json_gz(c100_dir / 'main' / f'stream_{i:02d}_{arm}.json.gz')
                      for i in STREAMS for arm in a4_run.ARMS}
    for phase, rows in records.items():
        archived = old100_records if PHASES[phase][0]['set'] == 'c100' else old10_records
        for (i, arm), record in rows.items():
            reference = archived[i, 'ER']
            if any(record[key] != reference[key] for key in ('name', 'tasks')):
                raise ValueError(f'{phase}, stream {i}, arm {arm}: task pairing differs from the archive')
    old10 = {key: record['result'] for key, record in old10_records.items()}
    old10_arms, old100_arms = archive_arms(old10), archive_arms(old100)
    historic_checks = dict(c10=a4_analysis.a4a_checks(old10_records)['all_pass'],
                           c100=c100_analysis.factorial(old100, 20)['all_pass'])

    invariant_details = {
        phase: (check_gn(records[phase], old10 if phase == 'gn_c10' else old100)
                if phase.startswith('gn_') else check_bundles(records[phase], phase))
        for phase in PHASES
    }
    checks_pass = all(all(v for k, v in row.items() if k not in ('stream', 'task'))
                      for checks in invariant_details.values() for row in checks)
    r1 = {dataset: gn_summary(records[f'gn_{dataset}'], historic)
          for dataset, historic in (('c10', old10_arms), ('c100', old100_arms))}
    r2 = {}
    for mem, phase in MEMORY_PHASES.items():
        arms = bundle_arms(records[phase], phase)
        r2[str(mem)] = describe(arms, (*WRITE, *RETRIEVAL, *MEMORY, ORACLE[1], ORACLE[3]))
        r2[str(mem)]['bn_rms_vs_seen_recal'] = displacements(arms)
    r3 = moment_summary(records['mom_c10'])
    oracle = bundle_arms(records['oracle_c100'], 'oracle_c100')
    r4 = describe(oracle, ORACLE)
    r4['bn_rms_vs_seen_recal'] = displacements(oracle)
    r4['gain_closure'] = {base: closure(oracle, base) for base in BASE_ARMS}

    new10 = bundle_arms(records['mom_c10'], 'mom_c10')
    # The identity check covers both trajectories in each experiment.
    legacy10_for_identity = {(i, a): old10_records[i, 'ER' if a == 'ER-bundle' else 'MIR-clean']
                            for i, a in records['mom_c10']}
    repro10 = reproduction(new10, old10_arms, legacy10_for_identity, records['mom_c10'])
    repro100 = reproduction(oracle, old100_arms, old100_records, records['oracle_c100'])
    common_pairs = (('ER+mem_recal', 'ER'), ('MIR-clean+mem_recal', 'MIR-clean'), ('MIR-clean', 'ER'))
    repro10['paired_conclusions'] = paired_reproduction(new10, old10_arms, (*WRITE, *common_pairs))
    repro100['paired_conclusions'] = paired_reproduction(oracle, old100_arms, common_pairs)
    repro_ok = all(x['all_available_exact'] and x['environment_all_same'] for x in (repro10, repro100))
    return dict(all_pass=bool(checks_pass and all(historic_checks.values()) and repro_ok),
                jobs=sum(map(len, records.values())), streams=len(STREAMS), df=len(STREAMS) - 1,
                current_invariants_all_pass=bool(checks_pass), historical_invariants=historic_checks,
                invariant_checks=invariant_details, historical_reproduction={'c10': repro10, 'c100': repro100},
                R1=r1, R2=r2, R3=r3, R4=r4)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS)
    args = parser.parse_args()
    numbers = make_numbers(args.out)
    print(json.dumps(numbers, allow_nan=False, sort_keys=True, indent=2))
    return 0 if numbers['all_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
