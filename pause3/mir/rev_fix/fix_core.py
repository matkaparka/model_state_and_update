"""Run frozen training trajectories with paired normalization evaluations."""
from __future__ import annotations

from collections import Counter
import hashlib
import sys
import time

import numpy as np
import torch

from fix_run import ADDON

sys.path.insert(0, str(ADDON))
import rev_core as revision

from rev_core import ac, mc, md


def seen_ids(order, stream, task, *, shuffle):
    ids = np.concatenate([batches.reshape(-1) for batches in order[:task + 1]])
    return md.rng(stream, 'seen_recal_shuf', task).permutation(ids) if shuffle else ids


def calibration_composition(ids, labels, tasks, max_batch):
    """Describe the exact near-equal batches consumed by bn_recalibrate."""
    ids = np.asarray(ids, dtype='<i8')
    task_of_class = np.empty(sum(map(len, tasks)), dtype=np.int64)
    for index, classes in enumerate(tasks):
        task_of_class[classes] = index
    groups = (len(ids) + max_batch - 1) // max_batch
    batches = np.array_split(labels[ids], groups)
    task_counts = Counter(len(np.unique(task_of_class[batch])) for batch in batches)
    class_counts = Counter(len(np.unique(batch)) for batch in batches)
    return dict(images=len(ids), batches=groups, ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                tasks_per_batch=dict(sorted(task_counts.items())),
                classes_per_batch=dict(sorted(class_counts.items())))


def run_seen_arm(cfg, data, order, tasks, stream, arm, device):
    if arm not in ('ER', 'MIR-clean'):
        raise ValueError(f'Unsupported seen-recalibration arm: {arm}')
    spec = cfg['spec']
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(spec['n_classes'], cfg['nf'], spec['input_size']).to(device).train()
    is_er = arm == 'ER'
    scorer = None if is_er else ac.mir_scores_clean
    eval_args = revision._eval_args(cfg, data)
    max_batch = cfg['recal_batch']
    observations = {name: [] for name in ('raw', 'mem_recal', 'seen_recal_shuf')}
    started = time.perf_counter()

    for task, task_start, memory, hashes, replay_n, candidate_n in revision._train_tasks(
            cfg, model, data, order, stream, er=is_er, scorer=scorer):
        state = mc.get_state(model)
        raw_buffer = ac.buffer_sha256(model)
        raw_mode = model.training
        inputs = [('raw', None), ('mem_recal', memory.slot_id[:memory.current]),
                  ('seen_recal_shuf', seen_ids(order, stream, task, shuffle=True))]
        if task == len(tasks) - 1:
            inputs.append(('seen_recal_seq', seen_ids(order, stream, task, shuffle=False)))

        for name, ids in inputs:
            evaluation_start = task_start if ids is None else time.perf_counter()
            try:
                if ids is not None:
                    ac.bn_recalibrate(model, data, ids, max_batch)
                row, by_class, audit = revision._record_bn(model, eval_args, tasks, hashes, evaluation_start)
            finally:
                mc.set_state(model, state)
                model.train(raw_mode)
                if (ac.param_sha256(model) != hashes['param_sha256']
                        or ac.buffer_sha256(model) != raw_buffer or model.training != raw_mode):
                    raise AssertionError(f'{stream}, task {task}, {name}: evaluation altered training state')
            if ids is not None:
                audit['calibration'] = calibration_composition(ids, data.y_train_np, tasks, max_batch)
            if name == 'seen_recal_seq':
                sequential = dict(acc_row=row, final_per_class=by_class, final_acc=float(np.mean(row)),
                                  end_old=float(np.mean(row[:-1])), task_end=[audit], seconds=audit['seconds'])
            else:
                observations[name].append((row, by_class, audit))

    variants = {}
    for name, sequence in observations.items():
        rows, by_class, audit = zip(*sequence, strict=True)
        variants[name] = revision._arm_summary(rows, by_class[-1], list(audit), replay_n, candidate_n,
                                               sum(task['seconds'] for task in audit))
    variants['seen_recal_seq'] = sequential
    return dict(variants=variants, seconds=time.perf_counter() - started, restored=True)
