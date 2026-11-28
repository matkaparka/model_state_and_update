"""CPU regression tests for the two changes specific to the miniImageNet confirmation."""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mir_core as mc
import mir_data as md
import mir_run as mr


def test_public_class_permutation():
    labels = np.tile(np.arange(25), 2)
    ids = np.arange(len(labels))
    counts = np.array([2] * 25 + [1] * 25)
    seed_keys = ('mini-confirm-0', 'ckpt', 4, 40, 'public-classes')
    class_order = md.rng(*seed_keys).permutation(np.arange(25))
    assert set(class_order[:10]) != set(range(10))
    expected = np.concatenate([class_order + 25, class_order])
    for k in (10, 30):
        for positions in (ids, ids[::-1]):
            actual = mc.public_rule(ids[positions], labels[positions], counts, k, class_rng=md.rng(*seed_keys))
            np.testing.assert_array_equal(actual, expected[:k])


def test_secondary_evaluation_is_read_only():
    mr.numerics()
    model = mc.ResNet18(4, nf=2)
    data = mc.Data(md.synthetic(n_classes=4, n_train=2, n_test=2), 'cpu')
    mc.new_batch_grads(model, *data.batch(np.arange(4)))
    state = mc.get_state(model)
    grads = mc.get_grads(model)
    before = torch.get_rng_state()
    for training in (True, False):
        model.train(training)
        mc.evaluate(model, data, torch.arange(8), n_classes=4, batch=4)
        assert model.training == training
        assert all(torch.equal(a, b) for a, b in zip(state, mc.get_state(model)))
        assert all(torch.equal(a, b) for a, b in zip(grads, mc.get_grads(model)))
        assert torch.equal(before, torch.get_rng_state())


def test_resume_checks_existing_streams_before_starting_missing_ones(tmp_path, monkeypatch):
    mr.write_json_gz(tmp_path / 'stream_01.json.gz', {'stream': 4})
    monkeypatch.setattr(mr.mir_confirm, 'confirmation_provenance', lambda *args: {})
    monkeypatch.setattr(md, 'load_npz', lambda *args: pytest.fail('training arrays loaded before checking saved IDs'))
    args = Namespace(config='mini', out=tmp_path, streams='0,1', data=tmp_path / 'mini.npz', device='cpu')
    with pytest.raises(ValueError, match='stream identity'):
        mr.cmd_run(args)


def test_after10_counts_optimizer_updates_on_the_same_future(monkeypatch):
    mr.numerics()
    old, cur = [0, 1], [2, 3]
    spec = dict(name='synthetic', n_classes=4, tasks=[old, cur], n_valid_per_class=1, input_size=(3, 32, 32))
    cfg = dict(set='test-10', spec=spec, lr=0.05, nf=2, batch=2, replay=2, cand=4, mem=32, updates=3,
               flip_p=0.5, fork_tasks=[1], ckpts=[2], futures=2, window=10, eval_batch=8,
               secondary_updates=10, public_order='checkpoint_permutation')
    arrays = md.synthetic(n_classes=4, n_train=16, n_test=4)
    data = mc.Data(arrays, 'cpu')
    split = md.split_by_class(spec, arrays['y_train'])

    # Count real SGD calls since restoration of each post-decision checkpoint. Keep the
    # production evaluator and compare its ordered observations to the serialized tensors.
    steps, seen = {}, {10: [], 32: []}
    restore, update, evaluate = mc.set_state, mc.replay_and_step, mc.evaluate

    def track_restore(model, state):
        restore(model, state)
        steps[model] = 0

    def track_update(model, *args):
        update(model, *args)
        if model in steps:
            steps[model] += 1

    def track_eval(model, *args):
        correct, total, preds = evaluate(model, *args)
        count = steps.get(model)
        if count in seen:
            seen[count].append(mc.scores_from_counts(correct, total, old, cur))
        return correct, total, preds

    monkeypatch.setattr(mc, 'set_state', track_restore)
    monkeypatch.setattr(mc, 'replay_and_step', track_update)
    monkeypatch.setattr(mc, 'evaluate', track_eval)
    checkpoint, = mr.run_stream(cfg, data, split, 0, 'cpu')['forks']
    assert checkpoint['updates_per_branch'] == 33
    for key, count in [('after10', 10), ('window', 32)]:
        values = [checkpoint[key][state][batch][future]
                  for future in range(2) for state in (0, 1) for batch in range(len(checkpoint['batches']))]
        assert values == seen[count]
