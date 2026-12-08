"""Independent, resumable GPU jobs for the four ordered revision experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from c100_data import C100_SPEC, HERE, MIR, ROOT, RUNS, checked_arrays, md, write_json
import c100_core as core
import a4_run as a4
import mir_core as mc
import mir_run as mr

MAIN = dict(set='c100', spec=C100_SPEC, lr=.1, nf=20, batch=10, replay=10, cand=50, mem=5000,
            updates=1, eval_batch=2500, recal_batch=500)
MECH1 = dict(MAIN, cand=25, updates=3)
MECH2 = dict(MAIN, spec=dict(C100_SPEC, n_tasks=10, classes_per_task=10))
FORKS = dict(MAIN, flip_p=.5, fork_tasks=[4, 9, 14, 19], ckpts=[40, 110, 180], futures=4, window=32,
             secondary_updates=10, public_order='checkpoint_permutation')
BLOCKS = dict(FORKS, ckpts=[60, 160], futures=2, block=50, tail=10, reads=[1, 10, 50, 60])
PHASES = {
    'main': [('main', MAIN, a4.ARMS)],
    'mechanism': [('m1', MECH1, a4.ARMS), ('m2', MECH2, a4.ARMS)],
    'fix': [('fix_c10', a4.A4A['c10'], ('MIR-clean', 'MIR-eval')), ('fix_c100', MAIN, ('MIR-eval',))],
    'forks': [('forks', FORKS, ('forks',))],
}


def lf_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify_freeze(freeze_path, root=ROOT):
    payload = json.loads(freeze_path.read_text(encoding='utf-8'))
    bad = [key for key, digest in payload['files'].items()
           if not (root / key).is_file() or lf_digest(root / key) != digest]
    if bad:
        raise ValueError(f'{freeze_path.name}: digest mismatch: {bad}')
    return lf_digest(freeze_path)


def stream_setup(cfg, data, index):
    spec = cfg['spec']
    stream = f'c100_s{index:02d}' if spec['name'] == 'c100' else f"{cfg['set']}-{index}"
    tasks = md.stream_tasks(spec, stream)
    split = md.split_by_class(spec, data.y_train_np)
    order = md.stream_order(spec, stream, md.task_train(split['by_class'], tasks), cfg['batch'])
    return stream, tasks, order


def job_path(out, name, index, arm):
    return out / name / f'stream_{index:02d}_{arm}.json.gz'


def jobs(phase):
    for name, _, arms in PHASES[phase]:
        # Interleave arms within a stream so complete pairs are available early.
        for index in range(15):
            for arm in arms:
                yield name, index, arm


def run_forks(cfg, data, order, tasks, stream, device):
    rec = core.rec_template()
    capture = dict(cfg, ckpts=sorted(set(cfg['ckpts'] + BLOCKS['ckpts'])))
    base = core.run_arm(capture, data, order, tasks, stream, 'MIR-orig', device, rec=rec)
    started = time.perf_counter()
    single = mr.run_forks(cfg, data, order, tasks, stream, rec, device)
    blocks = a4.run_block_forks(BLOCKS, data, order, tasks, stream, rec, 'orig', device)
    core.block_coverage(BLOCKS, data.y_train_np, order, tasks, stream, blocks)
    return dict(base=base, single=single, blocks=blocks, block_mode='orig',
                seconds=time.perf_counter() - started)


def execute(name, index, arm, out):
    path = job_path(out, name, index, arm)
    cfg, arms = next((cfg, arms) for configurations in PHASES.values()
                     for name0, cfg, arms in configurations if name0 == name)
    if arm not in arms:
        raise ValueError(f'{arm} is not in {name}')
    freeze_sha = verify_freeze(HERE / 'freeze.json')
    directory = out / 'data'
    is_c10 = cfg['spec']['name'] == 'c10'
    info = (MIR / 'runs' / 'c10_dev1' / 'cifar10_info.json' if is_c10
            else directory / 'cifar100_info.json')
    metadata = dict(experiment=name, stream=index, arm=arm, freeze_sha256=freeze_sha,
                    data_arrays_sha256=json.loads(info.read_text(encoding='utf-8'))['arrays'])
    if path.exists():
        prior = a4.read_json_gz(path)
        if all(prior[k] == v for k, v in metadata.items()):
            print(f'Already complete: {name} {index} {arm}', flush=True)
            return
        raise ValueError(f'Previously recorded experiment differs from requested run: {path.name}')

    array_file = directory / ('cifar10.npz' if is_c10 else 'cifar100.npz')
    arrays = checked_arrays(array_file, info)
    mr.numerics()
    if not torch.cuda.is_available():
        raise RuntimeError('The experiment launcher requires a Vast.ai CUDA instance')
    device = 'cuda'
    data = mc.Data(arrays, device)
    stream, tasks, order = stream_setup(cfg, data, index)
    started = time.perf_counter()
    result = (run_forks(cfg, data, order, tasks, stream, device) if name == 'forks'
              else core.run_arm(cfg, data, order, tasks, stream, arm, device,
                                picks=(arm in ('MIR-clean', 'MIR-eval') and name in ('main', 'fix_c10', 'fix_c100'))))
    path.parent.mkdir(parents=True, exist_ok=True)
    a4.write_json_gz(path, dict(metadata, name=stream, tasks=tasks, config=a4.b_config_record(cfg),
                               env=a4.env_record(device), result=result, seconds=time.perf_counter() - started))
    print(f'{name} {index:02d} {arm}: complete in {time.perf_counter() - started:.1f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('jobs')
    listing.add_argument('phase', choices=PHASES)
    run = sub.add_parser('run')
    run.add_argument('experiment', choices=[v[0] for p in PHASES.values() for v in p])
    run.add_argument('stream', type=int, choices=range(15))
    run.add_argument('arm')
    run.add_argument('--out', type=Path, default=RUNS)
    sub.add_parser('verify')
    args = parser.parse_args()
    if args.command == 'jobs':
        for job in jobs(args.phase):
            print(*job)
    elif args.command == 'verify':
        for freeze in (MIR / 'confirm_freeze.json', MIR / 'addon_freeze.json', HERE / 'freeze.json'):
            print(freeze.name, verify_freeze(freeze))
    else:
        execute(args.experiment, args.stream, args.arm, args.out)


if __name__ == '__main__':
    main()
