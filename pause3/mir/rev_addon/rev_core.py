"""Training and task-end evaluation for the Pause3 normalization experiments."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


def _mir_directory():
    for parent in Path(__file__).resolve().parents:
        if (parent / 'confirm_freeze.json').is_file():
            return parent
        if (parent / 'mir' / 'confirm_freeze.json').is_file():
            return parent / 'mir'
    raise FileNotFoundError('Could not locate the frozen Pause3 MIR source')


MIR = _mir_directory()
sys.path[:0] = [str(MIR), str(MIR / 'addon'), str(MIR / 'c100')]

import a4_core as ac
import a4_run as a4
import c100_core as cc
import mir_core as mc
import mir_data as md


def make_gn_resnet18(n_classes, nf, input_size, num_groups=4):
    """Replace BN after the frozen ResNet constructor has initialized all weights."""
    model = mc.ResNet18(n_classes, nf, input_size)
    for module in list(model.modules()):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                replacement = nn.GroupNorm(num_groups, child.num_features, eps=child.eps, affine=child.affine)
                setattr(module, name, replacement)
    if ac.bn_layers(model) or list(model.buffers()):
        raise AssertionError('GroupNorm model still has running buffers')
    if sum(isinstance(module, nn.GroupNorm) for module in model.modules()) != 20:
        raise AssertionError('Expected exactly 20 GroupNorm layers')
    return model


class ShadowBNManager:
    """Track statistics on the same inputs using native BatchNorm2d modules."""

    def __init__(self, model, specs):
        self.layers = ac.bn_layers(model)
        self.banks = {}
        for name, (momentum, _) in specs.items():
            bank = [nn.BatchNorm2d(layer.num_features, eps=layer.eps, momentum=momentum,
                                   affine=False, track_running_stats=True,
                                   device=layer.running_mean.device, dtype=layer.running_mean.dtype)
                    for layer in self.layers]
            for layer, shadow in zip(self.layers, bank, strict=True):
                if layer.running_mean.is_cuda:
                    # Defined scale and bias select the live layer's cuDNN kernel.
                    # These are fixed tensors, and the shadow output is discarded.
                    del shadow.weight, shadow.bias
                    shadow.register_buffer('weight', torch.ones_like(layer.weight), persistent=False)
                    shadow.register_buffer('bias', torch.zeros_like(layer.bias), persistent=False)
            self.banks[name] = bank
        self._hooks = []
        self._mode = 'all'
        if self.banks:
            for index, layer in enumerate(self.layers):
                all_banks = tuple(bank[index] for bank in self.banks.values())
                writers = tuple(self.banks[name][index] for name, (_, include_cand) in specs.items()
                                if include_cand)
                self._hooks.append(layer.register_forward_pre_hook(self._hook_for(all_banks, writers)))

    def _hook_for(self, all_banks, writers):
        groups = {'all': all_banks, 'write_only': writers, 'off': ()}

        def forward_pre_hook(_layer, inputs):
            active = groups[self._mode]
            if active:
                with torch.no_grad():
                    x = inputs[0].detach()
                    for shadow in active:
                        shadow(x)

        return forward_pre_hook

    @contextmanager
    def mode(self, name):
        previous = self._mode
        self._mode = name
        try:
            yield
        finally:
            self._mode = previous

    def close(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def copy_to_model(self, name):
        with torch.no_grad():
            for live, shadow in zip(self.layers, self.banks[name], strict=True):
                live.running_mean.copy_(shadow.running_mean)
                live.running_var.copy_(shadow.running_var)
                live.num_batches_tracked.copy_(shadow.num_batches_tracked)


def _train_tasks(cfg, model, data, order, stream, *, er, scorer):
    """Advance the frozen learner and yield its audit state at each task boundary."""
    batch, replay_size, candidate_size, lr, updates = (
        cfg[key] for key in ('batch', 'replay', 'cand', 'lr', 'updates'))
    memory = mc.Memory(cfg['mem'])
    rng_res, rng_er, rng_cand = (md.rng(stream, key) for key in ('reservoir', 'er', 'cand'))
    replay_log, candidate_log = ac.IdLog(), ac.IdLog()
    for task, batches in enumerate(order):
        task_start = time.perf_counter()
        for step, ids in enumerate(batches):
            x, y = data.batch(ids)
            for _ in range(updates):
                mc.new_batch_grads(model, x, y)
                if task == 0:
                    mc.replay_and_step(model, lr)
                    continue

                eligible = memory.eligible_ids(task)
                required = max(candidate_size, replay_size) if scorer is not None else replay_size
                if len(eligible) < required:
                    raise AssertionError(f'{stream}, task {task}, step {step}: {len(eligible)} eligible < {required}')
                if scorer is not None:
                    cand = rng_cand.choice(eligible, candidate_size, replace=False)
                    scores = scorer(model, lr, *data.batch(cand))
                    candidate_log.add(cand)
                if er:
                    replay = rng_er.choice(eligible, replay_size, replace=False)
                else:
                    replay = cand[mc.top_k(scores, replay_size)]
                mc.replay_and_step(model, lr, *data.batch(replay))
                replay_log.add(replay)
            memory.add(ids, task, rng_res.random(batch))
        hashes = dict(param_sha256=ac.param_sha256(model), replay_ids_sha256=replay_log.hexdigest(),
                      cand_ids_sha256=candidate_log.hexdigest(), memory_sha256=memory.digest().hex())
        yield task, task_start, memory, hashes, replay_log.n, candidate_log.n


def _eval_args(cfg, data):
    return (data, torch.arange(len(data.y_test_np), device=data.device),
            cfg['spec']['n_classes'], cfg['eval_batch'])


def _observe(model, tasks, eval_args):
    correct, total, _ = mc.evaluate(model, *eval_args)
    by_task = [correct[classes].sum() / total[classes].sum() for classes in tasks]
    by_class = correct / total
    if not (np.isfinite(by_task).all() and np.isfinite(by_class).all()):
        raise AssertionError('Non-finite evaluation accuracy')
    return by_task, by_class.tolist()


def _arm_summary(rows, final_by_class, task_end, replay_n, candidate_n, seconds):
    return dict(a4.acc_summary(np.asarray(rows)), final_per_class=final_by_class,
                task_end=task_end, num_replays=replay_n, num_candidates=candidate_n, seconds=seconds)


def run_gn_arm(cfg, data, order, tasks, stream, arm, device):
    scorers = {'ER': None, 'MIR': mc.mir_scores, 'MIR-orig': mc.mir_scores,
               'MIR-clean': ac.mir_scores_clean, 'MIR-eval': cc.mir_scores_eval}
    scorer = scorers[arm]
    spec = cfg['spec']
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = make_gn_resnet18(spec['n_classes'], cfg['nf'], spec['input_size']).to(device).train()
    eval_args = _eval_args(cfg, data)
    buffer_hash = ac.buffer_sha256(model)
    rows, audit = [], []
    started = time.perf_counter()
    for _, task_start, _, hashes, replay_n, candidate_n in _train_tasks(
            cfg, model, data, order, stream, er=arm == 'ER', scorer=scorer):
        row, by_class = _observe(model, tasks, eval_args)
        rows.append(row)
        audit.append(dict(hashes, buffer_sha256=buffer_hash, bn_updates=0,
                          seconds=time.perf_counter() - task_start))
    return _arm_summary(rows, by_class, audit, replay_n, candidate_n, time.perf_counter() - started)


def _record_bn(model, eval_args, tasks, hashes, started):
    row, by_class = _observe(model, tasks, eval_args)
    counters = torch.stack([layer.num_batches_tracked for layer in ac.bn_layers(model)]).tolist()
    audit = dict(hashes, bn=cc.bn_moments(model), bn_updates=counters[0], bn_updates_per_layer=counters,
                 buffer_sha256=ac.buffer_sha256(model), seconds=time.perf_counter() - started)
    return row, by_class, audit


def run_bn_bundle(cfg, data, order, tasks, stream, arm, device, *, shadow_specs):
    arm = arm.removesuffix('-bundle')
    if arm not in ('ER', 'MIR', 'MIR-clean'):
        raise ValueError(f'Unsupported BN bundle {arm}')
    names = ('m01_nowrite', *shadow_specs, 'mem_recal', 'seen_recal')
    if len(set(names)) != len(names):
        raise ValueError('Shadow names must be unique and distinct from the live and recalibration names')
    spec = cfg['spec']
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(spec['n_classes'], cfg['nf'], spec['input_size']).to(device).train()
    manager = ShadowBNManager(model, shadow_specs)
    er = arm == 'ER'

    def score_candidates(model, lr, x, y):
        with manager.mode('write_only'):
            before = ac.cand_pass_clean(model, x, y)
        if not er:
            with manager.mode('off'):
                after = mc.virtual_pass(model, lr, x, y)
            return (after - before).cpu().numpy()

    scorer = score_candidates if shadow_specs or not er else None
    eval_args = _eval_args(cfg, data)
    results = {name: [] for name in names}
    started = time.perf_counter()
    try:
        for task, task_start, memory, hashes, replay_n, candidate_n in _train_tasks(
                cfg, model, data, order, stream, er=er, scorer=scorer):
            with manager.mode('off'):
                state = mc.get_state(model)
                live = _record_bn(model, eval_args, tasks, hashes, task_start)
                results['m01_nowrite'].append(live)
                original_buffer_hash = live[-1]['buffer_sha256']

                def restore():
                    mc.set_state(model, state)
                    if (ac.param_sha256(model) != hashes['param_sha256']
                            or ac.buffer_sha256(model) != original_buffer_hash or not model.training):
                        raise AssertionError(f'{stream}, task {task}: task-end evaluation altered training state')

                if shadow_specs:
                    try:
                        for name in shadow_specs:
                            evaluation_start = time.perf_counter()
                            manager.copy_to_model(name)
                            results[name].append(_record_bn(model, eval_args, tasks, hashes, evaluation_start))
                    finally:
                        restore()

                seen_ids = np.concatenate([batches.reshape(-1) for batches in order[:task + 1]])
                for name, ids in (('mem_recal', memory.slot_id[:memory.current]), ('seen_recal', seen_ids)):
                    evaluation_start = time.perf_counter()
                    try:
                        ac.bn_recalibrate(model, data, ids, cfg['recal_batch'])
                        results[name].append(_record_bn(model, eval_args, tasks, hashes, evaluation_start))
                    finally:
                        restore()
    finally:
        manager.close()

    variants = {}
    for name, observations in results.items():
        rows, by_class, audit = zip(*observations, strict=True)
        seconds = sum(record['seconds'] for record in audit)
        variants[name] = _arm_summary(rows, by_class[-1], list(audit), replay_n, candidate_n, seconds)
    return dict(variants=variants, seconds=time.perf_counter() - started, restored=True)


def bn_rms_displacement(bn_a, bn_b):
    """RMS running-mean displacement scaled by the variance of reference bn_b."""
    delta = np.asarray(bn_a['mean'], dtype=np.float64) - bn_b['mean']
    return float(np.sqrt(np.mean(np.square(delta) / (np.asarray(bn_b['var']) + 1e-5))))
