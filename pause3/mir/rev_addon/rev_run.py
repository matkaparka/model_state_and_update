"""Enumerate, verify, and run the paired Pause3 revision jobs."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'pause3/mir/confirm_freeze.json').is_file())
MIR = ROOT / 'pause3' / 'mir'
RUNS = MIR / 'runs/rev_addon'
C10_INFO = MIR / 'runs/c10_dev1/cifar10_info.json'
C100_INFO = MIR / 'runs/c100_neurocom/data/cifar100_info.json'
sys.path.insert(0, str(MIR.parent / 'reproduce'))
from release_hashes import lf_digest, verify_projection

FREEZE = HERE / 'freeze.json'
TORCH_VERSION = '2.14.0+cu130'
EMPTY_SHA256 = hashlib.sha256().hexdigest()

STREAMS = range(15)
BASE = dict(lr=.1, nf=20, batch=10, replay=10, cand=50, updates=1, eval_batch=2500, recal_batch=500)
C10 = dict(BASE, set='c10-dev', mem=1000)
C100 = dict(BASE, set='c100', mem=5000)
GN_ARMS = ('ER', 'MIR')
BUNDLE_ARMS = ('ER-bundle', 'MIR-bundle')
PHASES = {
    'gn_c10': (C10, GN_ARMS),
    'mom_c10': (C10, BUNDLE_ARMS),
    'mem_200': (dict(C10, mem=200), BUNDLE_ARMS),
    'mem_2000': (dict(C10, mem=2000), BUNDLE_ARMS),
    'mem_500': (dict(C10, mem=500), BUNDLE_ARMS),
    'gn_c100': (C100, GN_ARMS),
    'oracle_c100': (C100, ('ER', 'MIR-clean')),
}


def verify_all(historical_only=False):
    return verify_projection(HERE, historical_only=historical_only)


def jobs(phase='all'):
    names = PHASES if phase == 'all' else (phase,)
    for name in names:
        for index in STREAMS:
            for arm in PHASES[name][1]:
                yield name, index, arm


def job_path(out, name, index, arm):
    return Path(out) / name / f'stream_{index:02d}_{arm}.json.gz'


def shadow_specs(name):
    if name == 'oracle_c100':
        return {}
    specs = {'m01_write': (.1, True)}
    if name == 'mom_c10':
        specs.update(m001_nowrite=(.01, False), m001_write=(.01, True),
                     cma_nowrite=(None, False), cma_write=(None, True))
    return specs


def job_config(name, index, arm):
    config, arms = PHASES[name]
    if type(index) is not int or index not in STREAMS or arm not in arms:
        raise ValueError(f'Unknown job: {(name, index, arm)}')
    return config


def dataset(config):
    if config['set'] == 'c100':
        return 'cifar100', C100_INFO, 20, 100
    return 'cifar10', C10_INFO, 5, 10


def metadata_for(name, index, arm):
    config = job_config(name, index, arm)
    _, info, _, _ = dataset(config)
    return dict(experiment=name, stream=index, arm=arm, freeze_sha256=lf_digest(FREEZE),
                data_arrays_sha256=json.loads(info.read_text(encoding='utf-8'))['arrays'],
                name=(f'c100_s{index:02d}' if config['set'] == 'c100' else f'c10-dev-{index}'))


def validate_metrics(result, n_tasks, n_classes, *, bn=False):
    matrix = result['acc_matrix']
    audit = result['task_end']
    per_class = result['final_per_class']
    if (len(matrix) != n_tasks or len(audit) != n_tasks or len(per_class) != n_classes
            or any(len(row) != n_tasks for row in matrix)):
        raise ValueError('Unexpected task or class dimension')
    rates = [value for row in matrix for value in row] + per_class + [
        result[key] for key in ('final_acc', 'forgetting', 'peak_old', 'end_old')]
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1
               for value in rates):
        raise ValueError('Invalid accuracy or forgetting')
    hash_keys = ('param_sha256', 'replay_ids_sha256', 'memory_sha256', 'cand_ids_sha256', 'buffer_sha256')
    for task in audit:
        for key in hash_keys:
            value = task[key]
            if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'Invalid task checksum: {key}')
        if not math.isfinite(task['seconds']) or task['seconds'] <= 0:
            raise ValueError('Invalid task runtime')
        if bn:
            mean, var = (task['bn'][key] for key in ('mean', 'var'))
            counters = task['bn_updates_per_layer']
            if (not mean or len(mean) != len(var) or any(not math.isfinite(x) for x in mean)
                    or any(not math.isfinite(x) or x < 0 for x in var)
                    or len(counters) != 20 or any(type(n) is not int or n <= 0 for n in counters)
                    or set(counters) != {task['bn_updates']}):
                raise ValueError('Invalid task BN statistics or counters')
        elif task['buffer_sha256'] != EMPTY_SHA256 or task['bn_updates'] != 0:
            raise ValueError('Unexpected GroupNorm running statistics')


def validate_job(path, name, index, arm):
    """Reject truncated files, incomplete variants, and output from a different run."""
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        record = json.load(stream)
    for key, value in metadata_for(name, index, arm).items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f'{path.name}: {key} does not match the job')
    config, _ = PHASES[name]
    _, _, n_tasks, n_classes = dataset(config)
    if any(record['config'].get(key) != value for key, value in config.items()):
        raise ValueError(f'{path.name}: configuration does not match the job')
    tasks = record['tasks']
    if (len(tasks) != n_tasks or any(len(task) != n_classes // n_tasks for task in tasks)
            or sorted(c for task in tasks for c in task) != list(range(n_classes))):
        raise ValueError(f'{path.name}: invalid task partition')
    env = record['env']
    if (env['torch'] != TORCH_VERSION or env['cuda'] != '13.0' or 'RTX 4090' not in env['device']
            or env['capability'] != [8, 9]):
        raise ValueError(f'{path.name}: runtime differs from the pinned GPU environment')
    if not math.isfinite(record['seconds']) or record['seconds'] <= 0:
        raise ValueError(f'{path.name}: missing job runtime')
    result = record['result']
    if name.startswith('gn_'):
        validate_metrics(result, n_tasks, n_classes)
    else:
        variants = result['variants']
        expected = {'m01_nowrite', 'mem_recal', 'seen_recal', *shadow_specs(name)}
        if result['restored'] is not True or set(variants) != expected:
            raise ValueError(f'{path.name}: incomplete bundle or failed state restoration')
        for variant in variants.values():
            validate_metrics(variant, n_tasks, n_classes, bn=True)
    return record


def execute(name, index, arm, out, data_dir):
    verify_all()
    path = job_path(out, name, index, arm)
    if path.exists():
        validate_job(path, name, index, arm)
        print(f'{name} {index:02d} {arm}: already complete', flush=True)
        return

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(MIR / 'c100'), str(MIR / 'addon'), str(MIR)]
    import torch
    import a4_run as a4
    import c100_data as c100
    import mir_core as mc
    import mir_data as md
    import mir_run as mr
    import rev_core as core

    base = job_config(name, index, arm)
    data_name, info, _, _ = dataset(base)
    spec = c100.C100_SPEC if data_name == 'cifar100' else md.C10
    config = dict(base, spec=spec)
    meta = metadata_for(name, index, arm)
    mr.numerics()
    if not torch.cuda.is_available() or torch.__version__ != TORCH_VERSION or torch.version.cuda != '13.0':
        raise RuntimeError('The job requires CUDA 13.0 and PyTorch 2.14.0+cu130')
    device = 'cuda'
    env = a4.env_record(device)
    env['capability'] = list(torch.cuda.get_device_capability(device))
    if 'RTX 4090' not in env['device'] or env['capability'] != [8, 9]:
        raise RuntimeError(f'Unexpected device: {env["device"]}')
    arrays = c100.checked_arrays(data_dir / f'{data_name}.npz', info)
    data = mc.Data(arrays, device)
    stream = meta['name']
    tasks = md.stream_tasks(spec, stream)
    split = md.split_by_class(spec, data.y_train_np)
    order = md.stream_order(spec, stream, md.task_train(split['by_class'], tasks), config['batch'])
    started = time.perf_counter()
    arguments = (config, data, order, tasks, stream, arm, device)
    if name.startswith('gn_'):
        result = core.run_gn_arm(*arguments)
    else:
        result = core.run_bn_bundle(*arguments, shadow_specs=shadow_specs(name))
    record = dict(meta, tasks=tasks, config=a4.b_config_record(config), env=env, result=result,
                  seconds=time.perf_counter() - started)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as staging:
        tmp = Path(staging.name)
    try:
        with gzip.open(tmp, 'wt', encoding='utf-8') as output:
            json.dump(record, output, allow_nan=False, separators=(',', ':'))
        validate_job(tmp, name, index, arm)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'{name} {index:02d} {arm}: complete in {record["seconds"]:.1f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    verify = sub.add_parser('verify')
    verify.add_argument('--historical-only', action='store_true')
    listing = sub.add_parser('jobs')
    listing.add_argument('phase', choices=(*PHASES, 'all'))
    run = sub.add_parser('run')
    run.add_argument('experiment', choices=PHASES)
    run.add_argument('stream', type=int, choices=STREAMS)
    run.add_argument('arm')
    run.add_argument('--out', type=Path, default=RUNS)
    run.add_argument('--data', type=Path)
    args = parser.parse_args()
    if args.command == 'jobs':
        for job in jobs(args.phase):
            print(*job)
    elif args.command == 'run':
        execute(args.experiment, args.stream, args.arm, args.out, args.data or args.out / 'data')
    else:
        for path, digest in verify_all(getattr(args, 'historical_only', False)).items():
            print(path, digest)


if __name__ == '__main__':
    main()
