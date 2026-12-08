"""CPU checks for paired shuffling, frozen state, and the GroupNorm sweep."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest
import torch
from torch import nn

import fix_core as core
import fix_run
import mir_run as mr


@pytest.fixture(scope='module')
def small_stream():
    mr.numerics()
    device = os.environ.get('P3REV_TEST_DEVICE', 'cpu')
    tasks = [[0, 1], [2, 3], [4, 5]]
    spec = dict(name='fix-synthetic', n_classes=6, tasks=tasks, n_valid_per_class=1,
                input_size=(3, 32, 32))
    config = dict(spec=spec, nf=4, batch=4, replay=4, cand=6, mem=16, lr=.1, updates=1,
                  eval_batch=20, recal_batch=9)
    data = core.mc.Data(core.md.synthetic(n_classes=6, n_train=8, n_test=2, seed=19), device)
    stream = 'fix-synthetic-0'
    split = core.md.split_train(spec, data.y_train_np)
    order = core.md.stream_order(spec, stream, split['train'], config['batch'])
    return config, data, order, tasks, stream, device


def test_prior_freezes_and_complete_job_grid():
    assert len(fix_run.verify_all(historical_only=True)) == 4
    schedule = list(fix_run.jobs('all'))
    assert len(schedule) == len(set(schedule)) == 330
    assert sum(name.startswith('seen_') for name, _, _ in schedule) == 150
    assert sum(name.startswith('gn_') for name, _, _ in schedule) == 180
    for phase in fix_run.PHASES:
        assert len(list(fix_run.jobs(phase))) == 30


def test_shuffling_preserves_seen_ids_and_uses_per_task_key(small_stream):
    _, data, order, _, stream, _ = small_stream
    held_out = core.md.split_by_class(small_stream[0]['spec'], data.y_train_np)['valid']
    for task, _ in enumerate(order):
        seen = np.concatenate([part.ravel() for part in order[:task + 1]])
        result = core.seen_ids(order, stream, task, shuffle=True)
        expected = core.md.rng(stream, 'seen_recal_shuf', task).permutation(seen)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result, core.seen_ids(order, stream, task, shuffle=True))
        np.testing.assert_array_equal(seen, core.seen_ids(order, stream, task, shuffle=False))
        np.testing.assert_array_equal(np.sort(result), np.sort(seen))
        assert len(np.unique(result)) == len(result)
        assert not np.intersect1d(result, held_out).size
        assert not np.array_equal(result, seen)


def test_shuffled_recalibration_batches_mix_tasks():
    labels = np.repeat(np.arange(10), 250)
    tasks = [[2 * task, 2 * task + 1] for task in range(5)]
    order = [np.arange(task * 500, (task + 1) * 500).reshape((-1, 10)) for task in range(5)]
    seq_ids = core.seen_ids(order, 'coverage', 4, shuffle=False)
    shuf_ids = core.seen_ids(order, 'coverage', 4, shuffle=True)
    audit = core.calibration_composition(shuf_ids, labels, tasks, 500)
    assert audit['tasks_per_batch'] == {5: 5}
    assert audit['classes_per_batch'] == {10: 5}
    assert audit['ids_sha256'] == hashlib.sha256(shuf_ids.astype('<i8').tobytes()).hexdigest()
    assert core.calibration_composition(seq_ids, labels, tasks, 500)['tasks_per_batch'] == {1: 5}
    for part in np.array_split(shuf_ids, 5):
        # A keyed permutation samples all tasks roughly in proportion to their counts.
        assert (np.abs(np.bincount(labels[part] // 2, minlength=5) - 100) <= 30).all()


@pytest.mark.parametrize('arm', ['ER', 'MIR-clean'])
def test_paired_states_and_archival_evaluators(small_stream, arm):
    cfg, data, order, tasks, stream, device = small_stream
    observed = core.run_seen_arm(cfg, data, order, tasks, stream, arm, device)
    history = core.revision.run_bn_bundle(cfg, data, order, tasks, stream, arm, device, shadow_specs={})
    assert observed['restored'] is True
    for name, historical in (('raw', 'm01_nowrite'), ('mem_recal', 'mem_recal')):
        actual = observed['variants'][name]
        expected = history['variants'][historical]
        assert actual['acc_matrix'] == expected['acc_matrix']
        assert actual['final_per_class'] == expected['final_per_class']
        for a, b in zip(actual['task_end'], expected['task_end'], strict=True):
            assert {k: v for k, v in a.items() if k not in ('seconds', 'calibration')} == {
                k: v for k, v in b.items() if k != 'seconds'}
    seq = observed['variants']['seen_recal_seq']
    expected_seq = history['variants']['seen_recal']
    assert seq['acc_row'] == expected_seq['acc_matrix'][-1]
    assert seq['final_per_class'] == expected_seq['final_per_class']
    assert seq['task_end'][0]['buffer_sha256'] == expected_seq['task_end'][-1]['buffer_sha256']
    for task, (raw, mixed) in enumerate(zip(observed['variants']['raw']['task_end'],
                                            observed['variants']['seen_recal_shuf']['task_end'], strict=True)):
        assert mixed['param_sha256'] == raw['param_sha256']
        assert mixed['memory_sha256'] == raw['memory_sha256']
        ids = core.seen_ids(order, stream, task, shuffle=True)
        assert mixed['calibration'] == core.calibration_composition(ids, data.y_train_np, tasks, cfg['recal_batch'])


def test_groupnorm_reuses_the_frozen_initialization():
    seed = core.md.seed_int('fix-synthetic-0', 'init')
    torch.manual_seed(seed)
    bn = core.mc.ResNet18(10, 20, (3, 32, 32))
    torch.manual_seed(seed)
    gn = core.revision.make_gn_resnet18(10, 20, (3, 32, 32), num_groups=4)
    layers = [layer for layer in gn.modules() if isinstance(layer, nn.GroupNorm)]
    assert len(layers) == 20 and {layer.num_groups for layer in layers} == {4}
    assert not core.ac.bn_layers(gn) and not list(gn.buffers())
    assert core.ac.param_sha256(bn) == core.ac.param_sha256(gn)


@pytest.mark.parametrize('lr', [.01, .03, .05])
def test_groupnorm_scoring_modes_are_bit_identical(small_stream, lr):
    cfg, data, order, tasks, stream, device = small_stream
    modes = ('MIR', 'MIR-clean', 'MIR-eval')
    variants = [core.revision.run_gn_arm(dict(cfg, lr=lr), data, order, tasks, stream, arm, device) for arm in modes]
    original = variants[0]
    for equivalent in variants[1:]:
        assert equivalent['acc_matrix'] == original['acc_matrix']
        for expected, actual in zip(original['task_end'], equivalent['task_end'], strict=True):
            assert {k: v for k, v in expected.items() if k != 'seconds'} == {
                k: v for k, v in actual.items() if k != 'seconds'}
