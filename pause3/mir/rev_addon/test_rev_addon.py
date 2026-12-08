"""Check the packed normalization arms against independently trained native models."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from torch import nn

import rev_core as core

import a4_core as ac
import mir_core as mc
import mir_data as md
import mir_run as mr


@pytest.fixture(scope='module')
def small():
    mr.numerics()
    device = os.environ.get('P3REV_TEST_DEVICE', 'cpu')
    tasks = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
    spec = dict(name='rev-synthetic', n_classes=10, tasks=tasks, n_valid_per_class=1,
                input_size=(3, 32, 32))
    cfg = dict(spec=spec, nf=4, batch=4, replay=4, cand=8, mem=24, lr=.1, updates=1,
               eval_batch=20, recal_batch=11)
    data = mc.Data(md.synthetic(n_classes=10, n_train=8, n_test=2, seed=27), device)
    stream = 'rev-synthetic-0'
    split = md.split_train(spec, data.y_train_np)
    order = md.stream_order(spec, stream, split['train'], cfg['batch'])
    return cfg, data, order, tasks, stream, device


def _native_bn_arm(cfg, data, order, tasks, stream, arm, momentum, device):
    """Use the frozen training primitives with one independent set of live BN layers."""
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(cfg['spec']['n_classes'], cfg['nf'], cfg['spec']['input_size']).to(device).train()
    for layer in ac.bn_layers(model):
        layer.momentum = momentum
    memory = mc.Memory(cfg['mem'])
    res_rng, er_rng, cand_rng = (md.rng(stream, key) for key in ('reservoir', 'er', 'cand'))
    replay_log, candidate_log = ac.IdLog(), ac.IdLog()
    eval_ids = torch.arange(len(data.y_test_np), device=device)
    results = []
    for task, batches in enumerate(order):
        for ids in batches:
            mc.new_batch_grads(model, *data.batch(ids))
            if task == 0:
                mc.replay_and_step(model, cfg['lr'])
            else:
                eligible = memory.eligible_ids(task)
                # Record the paired pool even when ER performs no candidate forward.
                cand = cand_rng.choice(eligible, cfg['cand'], replace=False)
                candidate_log.add(cand)
                if arm.startswith('ER'):
                    replay = er_rng.choice(eligible, cfg['replay'], replace=False)
                    if arm == 'ER-BN':
                        mc.cand_pass(model, *data.batch(cand))
                else:
                    scorer = ac.mir_scores_clean if arm == 'MIR-clean' else mc.mir_scores
                    scores = scorer(model, cfg['lr'], *data.batch(cand))
                    replay = cand[mc.top_k(scores, cfg['replay'])]
                mc.replay_and_step(model, cfg['lr'], *data.batch(replay))
                replay_log.add(replay)
            memory.add(ids, task, res_rng.random(cfg['batch']))
        correct, total, _ = mc.evaluate(model, data, eval_ids, cfg['spec']['n_classes'], cfg['eval_batch'])
        layers = ac.bn_layers(model)
        results.append(dict(acc_row=[correct[c].sum() / total[c].sum() for c in tasks],
                            param_sha256=ac.param_sha256(model), buffer_sha256=ac.buffer_sha256(model),
                            replay_ids_sha256=replay_log.hexdigest(), cand_ids_sha256=candidate_log.hexdigest(),
                            memory_sha256=memory.digest().hex(),
                            mean=torch.cat([layer.running_mean for layer in layers]).cpu().clone(),
                            var=torch.cat([layer.running_var for layer in layers]).cpu().clone(),
                            counters=torch.stack([layer.num_batches_tracked for layer in layers]).cpu().clone()))
    return results


def _float_max_error(got, expected):
    got = torch.as_tensor(got, dtype=expected.dtype)
    if torch.equal(got, expected):
        return 0.
    next_value = torch.nextafter(expected, got)
    assert torch.equal(got, next_value), 'Running statistic differs from native BN by more than one ULP'
    return float((got - expected).abs().max())


def test_frozen_sources_unchanged():
    from rev_run import verify_all

    verify_all(historical_only=True)


def test_gn_initialization():
    seed = md.seed_int('rev-synthetic-0', 'init')
    torch.manual_seed(seed)
    bn = mc.ResNet18(10, 20, (3, 32, 32))
    torch.manual_seed(seed)
    gn = core.make_gn_resnet18(10, 20, (3, 32, 32))
    assert not ac.bn_layers(gn)
    assert not list(gn.buffers())
    groups = [layer for layer in gn.modules() if isinstance(layer, nn.GroupNorm)]
    assert len(groups) == 20
    assert {layer.num_groups for layer in groups} == {4}
    assert {layer.num_channels for layer in groups} == {20, 40, 80, 160}
    assert ac.param_sha256(bn) == ac.param_sha256(gn)


def test_gn_mir_modes_are_identical(small):
    cfg, data, order, tasks, stream, device = small
    results = [core.run_gn_arm(cfg, data, order, tasks, stream, arm, device)
               for arm in ('MIR-orig', 'MIR-clean', 'MIR-eval')]
    for got in results[1:]:
        assert got['acc_matrix'] == results[0]['acc_matrix']
        for original, candidate in zip(results[0]['task_end'], got['task_end'], strict=True):
            for key in ('param_sha256', 'replay_ids_sha256', 'cand_ids_sha256', 'memory_sha256'):
                assert original[key] == candidate[key], key


@pytest.mark.parametrize('family', ['ER', 'MIR'])
def test_shadow_bn_matches_native_arms(small, family, record_property):
    cfg, data, order, tasks, stream, device = small
    specs = dict(m01_write=(.1, True), m001_nowrite=(.01, False), m001_write=(.01, True),
                 cma_nowrite=(None, False), cma_write=(None, True))
    got = core.run_bn_bundle(cfg, data, order, tasks, stream, family, device, shadow_specs=specs)
    names = ('ER', 'ER-BN') if family == 'ER' else ('MIR-clean', 'MIR-orig')
    max_abs = 0.
    for tag, (momentum, write) in {'m01_nowrite': (.1, False), **specs}.items():
        expected = _native_bn_arm(cfg, data, order, tasks, stream, names[write], momentum, device)
        result = got['variants'][tag]
        assert result['acc_matrix'] == [row['acc_row'] for row in expected], tag
        for task, (actual, native) in enumerate(zip(result['task_end'], expected, strict=True)):
            for key in ('param_sha256', 'replay_ids_sha256', 'cand_ids_sha256', 'memory_sha256'):
                assert actual[key] == native[key], (tag, task, key)
            assert torch.equal(torch.as_tensor(actual['bn_updates_per_layer']), native['counters'])
            errors = [_float_max_error(actual['bn'][key], native[key]) for key in ('mean', 'var')]
            max_abs = max(max_abs, *errors)
            assert max(errors) < 1e-6, (tag, task, errors)
            if max(errors) == 0.:
                assert actual['buffer_sha256'] == native['buffer_sha256'], (tag, task)
    record_property('max_bn_abs_error', max_abs)
    print(f'{family} native-equivalence max BN absolute error: {max_abs:.9g}')
    assert got['restored'] is True


def test_recalibration_has_only_seen_training_ids_and_restores_state(small, monkeypatch):
    cfg, data, order, tasks, stream, device = small
    original = ac.bn_recalibrate
    ids_by_call = []
    states = []

    def recalibrate(model, data, ids, batch):
        states.append((ac.param_sha256(model), ac.buffer_sha256(model), model.training))
        ids_by_call.append(np.asarray(ids).copy())
        return original(model, data, ids, batch)

    monkeypatch.setattr(ac, 'bn_recalibrate', recalibrate)
    bundle = core.run_bn_bundle(cfg, data, order, tasks, stream, 'ER', device, shadow_specs={})
    assert bundle['restored'] is True
    mem = mc.Memory(cfg['mem'])
    rng = md.rng(stream, 'reservoir')
    held_out = md.split_by_class(cfg['spec'], data.y_train_np)['valid']
    for task, batches in enumerate(order):
        for ids in batches:
            mem.add(ids, task, rng.random(cfg['batch']))
        native = bundle['variants']['m01_nowrite']['task_end'][task]
        assert states[2 * task:2 * task + 2] == [
            (native['param_sha256'], native['buffer_sha256'], True)] * 2
        np.testing.assert_array_equal(ids_by_call[2 * task], mem.slot_id[:mem.current])
        np.testing.assert_array_equal(ids_by_call[2 * task + 1],
                                      np.concatenate([part.reshape(-1) for part in order[:task + 1]]))
        seen = ids_by_call[2 * task + 1]
        assert len(np.unique(seen)) == len(seen)
        assert not np.intersect1d(seen, held_out).size
