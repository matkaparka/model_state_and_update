"""CPU checks of the difference between an isolated score and a buffer write."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from c100_data import C100_SPEC, md, parse_records
from c100_analysis import check_stream, menu_bound
from c100_run import MAIN, MECH2, jobs, stream_setup
import a4_core as ac
import a4_run as a4
import c100_core as core
import mir_core as mc
import mir_run as mr


@pytest.fixture(scope='module')
def small():
    mr.numerics()
    spec = dict(name='c100-test', n_classes=4, tasks=None, n_tasks=2,
                classes_per_task=2, n_valid_per_class=2, input_size=(3, 32, 32))
    cfg = dict(MAIN, set='test', spec=spec, nf=2, batch=4, replay=4, cand=8, mem=48, eval_batch=20,
               recal_batch=20, flip_p=.5, fork_tasks=[1], ckpts=[2, 4], window=2, futures=2,
               secondary_updates=1, public_order='checkpoint_permutation')
    d = md.synthetic(n_classes=4, n_train=25, n_test=5, seed=17)
    data = mc.Data(d, 'cpu')
    stream, tasks, order = stream_setup(cfg, data, 0)
    return cfg, data, stream, tasks, order


def test_parse_fine_label_and_pixels():
    a = np.zeros((2, 3074), dtype=np.uint8)
    a[:, 0], a[:, 1] = [2, 6], [99, 20]
    a[1, 2 + 2 * 32 * 32 + 3 * 32 + 5] = 213
    x, y = parse_records(a.tobytes(), 2)
    assert x.shape == (2, 3, 32, 32) and x[1, 2, 3, 5] == 213
    assert y.tolist() == [99, 20]
    with pytest.raises(ValueError, match='3074'):
        parse_records(a.tobytes()[:-1], 2)


def test_streams_and_grouped_order():
    for i in range(15):
        name = f'c100_s{i:02d}'
        tasks = md.stream_tasks(C100_SPEC, name)
        broad = md.stream_tasks(MECH2['spec'], name)
        assert len(tasks) == 20 and len(broad) == 10
        assert sorted(sum(tasks, [])) == list(range(100))
        assert all(sorted(tasks[2*t] + tasks[2*t+1]) == classes for t, classes in enumerate(broad))
    assert [len(list(jobs(phase))) for phase in ('main', 'mechanism', 'fix', 'forks')] == [60, 120, 45, 15]


def test_factorial_recalibration_and_frozen_reproduction(small):
    cfg, data, stream, tasks, order = small
    results = {arm: core.run_arm(cfg, data, order, tasks, stream, arm, 'cpu') for arm in a4.ARMS}
    assert all(all(d.values()) for d in check_stream(results, 2))
    for arm in a4.ARMS:
        reference = a4.run_arm4(cfg, data, order, tasks, stream, arm, 'cpu', recal=arm in a4.RECAL_ARMS)
        got = results[arm]
        assert reference['acc_matrix'] == got['acc_matrix']
        assert reference['param_sha256'] == [r['param_sha256'] for r in got['task_end']]
        assert reference['buffer_sha256'] == [r['buffer_sha256'] for r in got['task_end']]
        if arm in a4.RECAL_ARMS:
            assert reference['recal']['acc_matrix'] == got['recal']['acc_matrix']


def test_eval_preserves_weights_buffers_and_modes(small):
    cfg, data, _, _, _ = small
    model = mr.new_model(cfg, 'cpu')
    mc.new_batch_grads(model, *data.batch(np.arange(4)))
    p, b = ac.param_sha256(model), ac.buffer_sha256(model)
    gradients = mc.get_grads(model)
    bn = ac.bn_layers(model)[0]
    bn.eval()
    modes = [module.training for module in model.modules()]
    x, y = data.batch(np.arange(5, 13))
    scores = core.mir_scores_eval(model, cfg['lr'], x, y)
    np.testing.assert_array_equal(scores, core.mir_scores_eval(model, cfg['lr'], x, y))
    assert (p, b) == (ac.param_sha256(model), ac.buffer_sha256(model))
    assert [module.training for module in model.modules()] == modes
    assert all(torch.equal(a, b) for a, b in zip(gradients, mc.get_grads(model)))


def test_forks_and_public_exposure_determinism(small):
    cfg, data, stream, tasks, order = small
    rec = core.rec_template()
    core.run_arm(cfg, data, order, tasks, stream, 'MIR-orig', 'cpu', rec=rec)
    single = mr.run_forks(cfg, data, order, tasks, stream, rec, 'cpu')
    repeated = mr.run_forks(cfg, data, order, tasks, stream, rec, 'cpu')
    for a, b in zip(single, repeated, strict=True):
        for key in a:
            if key not in ('mir_ms', 'public_ms'):
                assert a[key] == b[key], key
        assert menu_bound(a) >= 0 and len(a['after1'][0][0]) == 2
        assert len(bytes.fromhex(a['record_sha256'])) == hashlib.sha256().digest_size
    bcfg = dict(cfg, block=3, tail=2, reads=[1, 3, 5])
    blocks = a4.run_block_forks(bcfg, data, order, tasks, stream, rec, 'orig', 'cpu')
    core.block_coverage(bcfg, data.y_train_np, order, tasks, stream, blocks)
    for f in (f for c in blocks for f in c['futures']):
        v = f['coverage']
        assert all(np.isclose(sum(x['replay_class_counts']), 12) for x in [*v['own'], v['public'], v['random']])
        assert v['public']['entropy'] == pytest.approx(1.0)
