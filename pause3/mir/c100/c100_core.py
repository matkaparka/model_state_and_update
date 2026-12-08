"""Instrument the frozen A4 learning loop for the Neurocomputing revision."""
from __future__ import annotations

import time

import numpy as np
import torch

from c100_data import md
import a4_core as ac
import a4_run as a4
import mir_core as mc

ARMS = (*a4.ARMS, 'MIR-eval')


def mir_scores_eval(model, lr, x, y):
    """Use the same running statistics in both scoring passes."""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        before = mc.cand_pass(model, x, y)
        after = mc.virtual_pass(model, lr, x, y)
        return (after - before).cpu().numpy()
    finally:
        for module, training in modes:
            module.training = training


def bn_moments(model):
    layers = ac.bn_layers(model)
    return dict(mean=torch.cat([layer.running_mean for layer in layers]).tolist(),
                var=torch.cat([layer.running_var for layer in layers]).tolist())


def rec_template():
    return {k: {} for k in ('model', 'mem_start', 'counts_start', 'cand', 'rep', 'writes', 'mem_ckpt', 'counts_ckpt')}


def run_arm(cfg, data, order, tasks, stream, arm, device, *, rec=None, picks=False):
    """Identical SGD and reservoir operations to A4, with additional task-end audit records."""
    if arm not in ARMS:
        raise ValueError(arm)
    spec = cfg['spec']
    B, R, C, lr, U = (cfg[key] for key in ('batch', 'replay', 'cand', 'lr', 'updates'))
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(spec['n_classes'], cfg['nf'], spec['input_size']).to(device).train()
    mem = mc.Memory(cfg['mem'])
    r_res, r_er, r_cand = (md.rng(stream, k) for k in ('reservoir', 'er', 'cand'))
    counts = np.zeros(len(data.y_train_np), np.int32)
    test_idx = torch.arange(len(data.y_test_np), device=data.device)
    n_tasks = len(tasks)
    acc = np.empty((n_tasks, n_tasks))
    acc_rc = np.empty_like(acc) if arm in a4.RECAL_ARMS else None
    rep_log, cand_log = ac.IdLog(), ac.IdLog()
    audit, selected = [], []
    forks = set(cfg.get('fork_tasks', [])) if rec is not None else set()
    last = max(cfg['ckpts']) if forks else -1
    scorers = {'MIR-orig': mc.mir_scores, 'MIR-clean': ac.mir_scores_clean, 'MIR-eval': mir_scores_eval}
    eval_args = (data, test_idx, spec['n_classes'], cfg['eval_batch'])
    started, recal_seconds = time.perf_counter(), 0.0

    for t in range(n_tasks):
        keep = t in forks
        if keep:
            rec['model'][t] = mc.get_state(model)
            rec['mem_start'][t], rec['counts_start'][t] = mem.copy(), counts.copy()
            rec['cand'][t], rec['rep'][t], rec['writes'][t] = [], [], []
        for j, ids in enumerate(order[t]):
            if keep and j in cfg['ckpts']:
                rec['mem_ckpt'][(t, j)], rec['counts_ckpt'][(t, j)] = mem.copy(), counts.copy()
            x, y = data.batch(ids)
            candidate_trace, replay_trace = [], []
            for _ in range(U):
                mc.new_batch_grads(model, x, y)
                cand = replay = None
                if t:
                    eligible = mem.eligible_ids(t)
                    if arm != 'ER':
                        cand = r_cand.choice(eligible, C, replace=False)
                        xc, yc = data.batch(cand)
                        cand_log.add(cand)
                    if arm in ('ER', 'ER-BN'):
                        replay = r_er.choice(eligible, R, replace=False)
                        if arm == 'ER-BN':
                            mc.cand_pass(model, xc, yc)
                    else:
                        scores = scorers[arm](model, lr, xc, yc)
                        replay = cand[mc.top_k(scores, R)]
                    xr, yr = data.batch(replay)
                    mc.replay_and_step(model, lr, xr, yr)
                    counts[replay] += 1
                    rep_log.add(replay)
                    if picks:
                        selected.append(replay.tolist())
                else:
                    mc.replay_and_step(model, lr)
                candidate_trace.append(cand)
                replay_trace.append(replay)
            writes = mem.add(ids, t, r_res.random(B))
            if keep and j <= last:
                rec['cand'][t].append(candidate_trace)
                rec['rep'][t].append(replay_trace)
                rec['writes'][t].append(writes)

        correct, total, _ = mc.evaluate(model, *eval_args)
        for u, classes in enumerate(tasks):
            acc[t, u] = correct[classes].sum() / total[classes].sum()
        param_hash, buffer_hash = ac.param_sha256(model), ac.buffer_sha256(model)
        audit.append(dict(param_sha256=param_hash, buffer_sha256=buffer_hash,
                          replay_ids_sha256=rep_log.hexdigest(), memory_sha256=mem.digest().hex(),
                          cand_ids_sha256=cand_log.hexdigest(), bn_updates=int(ac.bn_layers(model)[0].num_batches_tracked),
                          bn=bn_moments(model)))
        if acc_rc is not None:
            start_recal = time.perf_counter()
            state = mc.get_state(model)
            ac.bn_recalibrate(model, data, mem.slot_id[:mem.current], cfg['recal_batch'])
            correct_rc, total_rc, _ = mc.evaluate(model, *eval_args)
            for u, classes in enumerate(tasks):
                acc_rc[t, u] = correct_rc[classes].sum() / total_rc[classes].sum()
            mc.set_state(model, state)
            if ac.param_sha256(model) != param_hash or ac.buffer_sha256(model) != buffer_hash or not model.training:
                raise AssertionError('Recalibration changed the training state')
            recal_seconds += time.perf_counter() - start_recal
    result = dict(a4.acc_summary(acc), final_per_class=(correct / total).tolist(),
                  task_end=audit, num_replays=rep_log.n, num_candidates=cand_log.n,
                  seconds=time.perf_counter() - started, picks=selected if picks else None)
    if acc_rc is not None:
        result['recal'] = dict(a4.acc_summary(acc_rc), seconds=recal_seconds,
                               final_per_class=(correct_rc / total_rc).tolist())
    return result


def _coverage(counts, classes):
    p = counts[classes] / counts[classes].sum()
    positive = p[p > 0]
    return dict(entropy=float(-np.sum(positive * np.log(positive)) / np.log(len(classes))),
                class_coverage=float(np.count_nonzero(p) / len(classes)),
                replay_class_counts=counts[classes].astype(int).tolist())


def block_coverage(cfg, labels, order, tasks, stream, checkpoints):
    """Recover public class counts using represented classes and validate every future digest.

    The public rule's within-class queue order changes sample identity but cannot change
    the class selected: it drains one sample per represented class per round.
    """
    mem = mc.Memory(cfg['mem'])
    rng = md.rng(stream, 'reservoir')
    look_up = {(p['task'], p['step']): p for p in checkpoints}
    for t, batches in enumerate(order):
        old = [c for task in tasks[:t] for c in task]
        for j, ids in enumerate(batches):
            record = look_up.get((t, j))
            if record is not None:
                for future_index, future in enumerate(record['futures']):
                    steps, digest = a4.block_future(cfg, order, stream, t, j, mem, future_index)
                    if digest != future['sha256']:
                        raise AssertionError(f'Block future differs: {stream}, {t}, {j}, {future_index}')
                    # A zero history is sufficient for class totals, since it only changes ties within a class.
                    empty_counts = np.zeros(len(labels), np.int32)
                    public = np.concatenate([mc.public_rule(c, labels[c], empty_counts, cfg['replay'])
                                             for _, c, _, _ in steps[:cfg['block']]])
                    uniform = np.concatenate([r for _, _, r, _ in steps[:cfg['block']]])
                    class_count = lambda ids: np.bincount(labels[np.asarray(ids).reshape(-1)],
                                                          minlength=cfg['spec']['n_classes'])
                    future['coverage'] = dict(
                        own=[_coverage(class_count(picks), old) for picks in future['own_picks']],
                        public=_coverage(class_count(public), old), random=_coverage(class_count(uniform), old))
            mem.add(ids, t, rng.random(cfg['batch']))
    return checkpoints
