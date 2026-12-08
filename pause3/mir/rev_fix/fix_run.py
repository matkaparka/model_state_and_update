"""Enumerate, verify and run the final Pause3 supplement."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
MIR = HERE.parent
ROOT = MIR.parent.parent
RUNS = MIR / 'runs' / 'rev_fix'
ADDON = MIR / 'rev_addon'
sys.path.insert(0, str(ADDON))
import rev_run as original

from release_hashes import verify_projection

FREEZE = HERE / 'freeze.json'
STREAMS = original.STREAMS
C10_INFO = original.C10_INFO
C100_INFO = original.C100_INFO
TORCH_VERSION = original.TORCH_VERSION
lf_digest = original.lf_digest
job_path = original.job_path
dataset = original.dataset


BN_ARMS = ('ER', 'MIR-clean')
GN_ARMS = ('ER', 'MIR')
PHASES = {
    'seen_c10_mem_200': (dict(original.C10, mem=200), BN_ARMS),
    'gn_c10_lr_001': (dict(original.C10, lr=.01), GN_ARMS),
    'seen_c10_mem_500': (dict(original.C10, mem=500), BN_ARMS),
    'gn_c10_lr_003': (dict(original.C10, lr=.03), GN_ARMS),
    'seen_c10_mem_1000': (original.C10, BN_ARMS),
    'gn_c10_lr_005': (dict(original.C10, lr=.05), GN_ARMS),
    'seen_c10_mem_2000': (dict(original.C10, mem=2000), BN_ARMS),
    'gn_c100_lr_001': (dict(original.C100, lr=.01), GN_ARMS),
    'seen_c100': (original.C100, BN_ARMS),
    'gn_c100_lr_003': (dict(original.C100, lr=.03), GN_ARMS),
    'gn_c100_lr_005': (dict(original.C100, lr=.05), GN_ARMS),
}


def verify_all(historical_only=False):
    return verify_projection(HERE, historical_only=historical_only)


def jobs(phase='all'):
    names = PHASES if phase == 'all' else (phase,)
    for name in names:
        for index in STREAMS:
            for arm in PHASES[name][1]:
                yield name, index, arm


def job_config(name, index, arm):
    config, arms = PHASES[name]
    if type(index) is not int or index not in STREAMS or arm not in arms:
        raise ValueError(f'Unknown job: {(name, index, arm)}')
    return config


def metadata_for(name, index, arm):
    config = job_config(name, index, arm)
    _, info, _, _ = dataset(config)
    return dict(experiment=name, stream=index, arm=arm, freeze_sha256=lf_digest(FREEZE),
                data_arrays_sha256=json.loads(info.read_text(encoding='utf-8'))['arrays'],
                name=f'c100_s{index:02d}' if config['set'] == 'c100' else f'c10-dev-{index}')


def _validate_calibration(audit, n_images, max_batch):
    info = audit['calibration']
    batches = (n_images + max_batch - 1) // max_batch
    digest = info['ids_sha256']
    if (info['images'] != n_images or info['batches'] != batches or audit['bn_updates'] != batches
            or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('The BN recalibration sample audit differs from the requested stream')
    for key in ('tasks_per_batch', 'classes_per_batch'):
        histogram = info[key]
        if sum(histogram.values()) != batches or any(int(k) < 1 or v < 1 for k, v in histogram.items()):
            raise ValueError(f'Invalid BN recalibration histogram: {key}')


def _validate_seen(result, config, n_tasks, n_classes):
    variants = result['variants']
    if result['restored'] is not True or set(variants) != {'raw', 'mem_recal', 'seen_recal_shuf', 'seen_recal_seq'}:
        raise ValueError('Incomplete paired evaluations or failed state restoration')
    terminal = variants['seen_recal_seq']
    terminal_row = terminal['acc_row']
    if (len(terminal_row) != n_tasks or not all(math.isfinite(x) and 0 <= x <= 1 for x in terminal_row)
            or not math.isfinite(terminal['seconds']) or terminal['seconds'] <= 0
            or not 0 <= terminal['end_old'] <= 1):
        raise ValueError('Invalid terminal sequential evaluation')
    # The sequential branch stores only its final evaluation. Reuse the common
    # one-row metric check for that audit without inserting unobserved outcomes.
    original.validate_metrics(dict(acc_matrix=[[terminal['final_acc']]], task_end=terminal['task_end'],
                                   final_per_class=terminal['final_per_class'], final_acc=terminal['final_acc'],
                                   forgetting=0, peak_old=terminal['end_old'], end_old=terminal['end_old']),
                              1, n_classes, bn=True)
    for name in ('raw', 'mem_recal', 'seen_recal_shuf'):
        original.validate_metrics(variants[name], n_tasks, n_classes, bn=True)
    training_keys = ('param_sha256', 'replay_ids_sha256', 'memory_sha256', 'cand_ids_sha256')
    images_per_task = 2370 if config['set'] == 'c100' else 9500
    for task, raw in enumerate(variants['raw']['task_end']):
        total_seen = (task + 1) * images_per_task
        inputs = {'mem_recal': min(config['mem'], total_seen), 'seen_recal_shuf': total_seen}
        if task == n_tasks - 1:
            inputs['seen_recal_seq'] = total_seen
        for name, count in inputs.items():
            audit = variants[name]['task_end'][-1 if name == 'seen_recal_seq' else task]
            if any(audit[k] != raw[k] for k in training_keys):
                raise ValueError(f'{name} changed the training trajectory')
            _validate_calibration(audit, count, config['recal_batch'])


def validate_job(path, name, index, arm):
    path = Path(path)
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        record = json.load(stream)
    for key, value in metadata_for(name, index, arm).items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f'{path.name}: {key} does not match the job')
    config = job_config(name, index, arm)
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
    if name.startswith('gn_'):
        original.validate_metrics(record['result'], n_tasks, n_classes)
    else:
        _validate_seen(record['result'], config, n_tasks, n_classes)
    return record


def execute(name, index, arm, out, data_dir):
    verify_all()
    path = job_path(out, name, index, arm)
    if path.exists():
        validate_job(path, name, index, arm)
        print(f'{name} {index:02d} {arm}: already complete', flush=True)
        return

    sys.dont_write_bytecode = True
    import fix_core as core
    import a4_run as a4
    import c100_data as c100
    import mir_run as mr
    import torch

    base = job_config(name, index, arm)
    data_name, info, _, _ = dataset(base)
    spec = c100.C100_SPEC if data_name == 'cifar100' else core.md.C10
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
    data = core.mc.Data(arrays, device)
    stream = meta['name']
    tasks = core.md.stream_tasks(spec, stream)
    split = core.md.split_by_class(spec, data.y_train_np)
    order = core.md.stream_order(spec, stream, core.md.task_train(split['by_class'], tasks), config['batch'])
    started = time.perf_counter()
    arguments = (config, data, order, tasks, stream, arm, device)
    runner = core.revision.run_gn_arm if name.startswith('gn_') else core.run_seen_arm
    result = runner(*arguments)
    record = dict(meta, tasks=tasks, config=a4.b_config_record(config), env=env, result=result,
                  seconds=time.perf_counter() - started)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as staging:
        tmp = Path(staging.name)
    try:
        with gzip.open(tmp, 'wt', encoding='utf-8') as handle:
            json.dump(record, handle, allow_nan=False, separators=(',', ':'))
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
