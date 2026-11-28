"""CPU tests for A4 (mir/addon/PLAN_A4.md §5): synthetic images and a narrow network. On the laptop run with
CUDA_VISIBLE_DEVICES=-1.

  python -m pytest -q test_a4.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / 'cloud'))
import addon_control as ctl  # noqa: E402
import a4_analysis as aa  # noqa: E402
import a4_core as ac  # noqa: E402
import a4_run as ar  # noqa: E402
import mir_core as mc  # noqa: E402
import mir_data as md  # noqa: E402
import mir_run as mr  # noqa: E402

SPEC = dict(name='syn', n_classes=6, tasks=[[0, 1], [2, 3], [4, 5]], n_valid_per_class=4, input_size=(3, 32, 32))
TINY = dict(set='test', spec=SPEC, lr=0.05, nf=4, batch=4, replay=4, cand=8, mem=48, updates=1, eval_batch=2500,
            recal_batch=16, fork_tasks=[1, 2], ckpts=[3, 6], futures=2, window=2, flip_p=0.5)
TINY3 = dict(TINY, set='test3', updates=3)
BSPEC = dict(SPEC, tasks=None, n_tasks=3, classes_per_task=2)
BTINY = dict(set='testb', spec=BSPEC, lr=0.05, nf=4, batch=4, replay=4, cand=8, mem=48, updates=1, flip_p=0.5,
             fork_tasks=[1, 2], ckpts=[3, 6], futures=2, block=4, tail=2, reads=[1, 2, 4, 6], eval_batch=2500)


@pytest.fixture(scope='module')
def world():
    mr.numerics()
    d = md.synthetic(n_classes=6, n_train=40, n_test=12, size=32, seed=1)
    return d, mc.Data(d, 'cpu'), md.split_by_class(SPEC, d['y_train'])


def setup_stream(cfg, split, i=0):
    stream = f"{cfg['set']}-{i}"
    tasks = md.stream_tasks(cfg['spec'], stream)
    order = md.stream_order(cfg['spec'], stream, md.task_train(split['by_class'], tasks), cfg['batch'])
    return stream, tasks, order


@pytest.fixture(scope='module')
def arms(world):
    d, data, split = world
    stream, tasks, order = setup_stream(TINY, split)
    return {arm: ar.run_arm4(TINY, data, order, tasks, stream, arm, 'cpu', recal=True) for arm in ar.ARMS}


def small_model(seed=0):
    torch.manual_seed(seed)
    m = mc.ResNet18(6, nf=4)
    m.train()
    return m


# ---- A4a core -----------------------------------------------------------------------------------------------------
def test_clean_scores_equal_original_without_side_effect(world):
    d, data, split = world
    a = small_model(3)
    x, y = data.batch(np.arange(8))
    xc, yc = data.batch(np.arange(40, 56))
    mc.new_batch_grads(a, x, y)
    b = copy.deepcopy(a)
    for p, q in zip(a.parameters(), b.parameters()):
        q.grad = p.grad.clone()
    before = ac.buffer_sha256(b)
    s_orig = mc.mir_scores(a, 0.05, xc, yc)
    s_clean = ac.mir_scores_clean(b, 0.05, xc, yc)
    assert np.array_equal(s_orig, s_clean)
    assert ac.buffer_sha256(b) == before and ac.buffer_sha256(a) != before
    assert ac.param_sha256(a) == ac.param_sha256(b)


def test_four_arms_pairwise_weights_and_ids(arms):
    er, erbn, mcl, mor = (arms[a] for a in ar.ARMS)
    assert er['param_sha256'] == erbn['param_sha256'] and er['replay_ids_sha256'] == erbn['replay_ids_sha256']
    assert er['buffer_sha256'][-1] != erbn['buffer_sha256'][-1]
    assert mcl['param_sha256'] == mor['param_sha256'] and mcl['replay_ids_sha256'] == mor['replay_ids_sha256']
    assert mcl['buffer_sha256'][-1] != mor['buffer_sha256'][-1]
    assert er['param_sha256'][-1] != mcl['param_sha256'][-1]
    assert er['cand_ids_sha256'] is None and len({erbn['cand_ids_sha256'], mcl['cand_ids_sha256'],
                                                  mor['cand_ids_sha256']}) == 1
    assert len({a['memory_sha256'] for a in arms.values()}) == 1
    assert er['param_fingerprint'] == erbn['param_fingerprint']


@pytest.mark.parametrize('cfg', [TINY, TINY3], ids=['one_update', 'three_updates'])
def test_er_and_mir_orig_match_mir_run(world, cfg):
    d, data, split = world
    stream, tasks, order = setup_stream(cfg, split)
    keys = ('acc_matrix', 'final_acc', 'forgetting', 'param_fingerprint', 'memory_sha256', 'replays', 'final_per_class')
    for new, old in (('ER', 'ER'), ('MIR-orig', 'MIR')):
        a = ar.run_arm4(cfg, data, order, tasks, stream, new, 'cpu')
        b = mr.run_arm(cfg, data, order, tasks, stream, old, 'cpu')
        assert {k: a[k] for k in keys} == {k: b[k] for k in keys}


def test_recalibration_leaves_training_untouched_and_depends_on_weights(world, arms):
    d, data, split = world
    stream, tasks, order = setup_stream(TINY, split)
    plain = ar.run_arm4(TINY, data, order, tasks, stream, 'ER', 'cpu', recal=False)
    for k in ('acc_matrix', 'param_sha256', 'buffer_sha256', 'replay_ids_sha256', 'final_per_class'):
        assert plain[k] == arms['ER'][k]
    assert 'recal' not in plain
    # the recalibrated scores use only weights and memory: identical within each weight-sharing pair
    assert arms['ER']['recal']['acc_matrix'] == arms['ER-BN']['recal']['acc_matrix']
    assert arms['MIR-clean']['recal']['acc_matrix'] == arms['MIR-orig']['recal']['acc_matrix']


def test_bn_recalibrate_gives_memory_mean_and_restores(world):
    d, data, split = world
    m = small_model(4)
    m.bn1.momentum = 0.3
    ids = np.arange(0, 48)
    ac.bn_recalibrate(m, data, ids, max_batch=16)
    x, _ = data.batch(ids)
    with torch.no_grad():
        z = m.conv1(x)
    assert torch.allclose(m.bn1.running_mean, z.mean((0, 2, 3)), atol=1e-5)
    assert m.bn1.momentum == 0.3 and m.training
    m.eval()
    ac.bn_recalibrate(m, data, ids, max_batch=500)
    assert not m.training


def test_a4a_job_record(world):
    d, data, split = world
    r = ar.run_a4a(TINY, data, split, 1, 'ER-BN', 'cpu')
    assert r['job'] == 'a4a' and r['name'] == 'test-1' and r['arm'] == 'ER-BN' and 'recal' not in r['result']
    assert set(r['config']) == {'set', 'lr', 'nf', 'batch', 'replay', 'cand', 'mem', 'updates', 'eval_batch',
                                'recal_batch', 'spec'}
    s = ar.acc_summary(np.array(r['result']['acc_matrix']))
    assert s['forgetting'] == pytest.approx(s['peak_old'] - s['end_old'])


# ---- A4b ----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def block_clean(world):
    d, data, split = world
    return ar.run_a4b(BTINY, data, md.split_by_class(BSPEC, d['y_train']), 0, 'clean', 'cpu')


def test_block_structure(block_clean):
    r = block_clean
    assert r['mode'] == 'clean' and len(r['tasks']) == 3 and sorted(sum(r['tasks'], [])) == list(range(6))
    assert [(c['task'], c['step']) for c in r['checkpoints']] == [(1, 3), (1, 6), (2, 3), (2, 6)]
    for c in r['checkpoints']:
        assert len(c['futures']) == 2 and c['futures'][0]['sha256'] != c['futures'][1]['sha256']
        for f in c['futures']:
            assert set(f['scores']) == set(ar.B_ARMS)
            assert all(len(f['scores'][a][s]) == len(BTINY['reads']) for a in ar.B_ARMS for s in (0, 1))
            assert all(len(f['own_picks'][s]) == BTINY['block'] for s in (0, 1))
            assert len(f['own_jaccard']) == BTINY['block']
            for a in ar.B_ARMS:
                for s in (0, 1):
                    for sc in f['scores'][a][s]:
                        assert 0 <= sc['main'] <= 1 and abs(sc['main'] - (sc['old'] + sc['cur']) / 2) < 1e-12


def test_block_deterministic(world, block_clean):
    d, data, split = world
    again = ar.run_a4b(BTINY, data, md.split_by_class(BSPEC, d['y_train']), 0, 'clean', 'cpu')
    strip = lambda r: json.dumps(dict(base={k: v for k, v in r['base'].items() if k not in ('seconds', 'select_ms')},
                                      ck=[dict(c, seconds=0, futures=[dict(f, mir_ms_mean=0) for f in c['futures']])
                                          for c in r['checkpoints']]), sort_keys=True)
    assert strip(again) == strip(block_clean)


@pytest.mark.parametrize('mode', ['clean', 'orig'])
def test_swap_with_own_picks_reproduces_own(world, mode):
    """Executing a state's own picks through the swap branch reproduces the own branch bit for bit, so the swap
    branch differs from own only through the partner's ids."""
    d, data, split = world
    split_b = md.split_by_class(BSPEC, d['y_train'])
    stream, tasks, order = setup_stream(BTINY, split_b)
    rec = dict(model={}, mem_start={}, counts_start={}, cand={}, rep={}, writes={}, mem_ckpt={}, counts_ckpt={})
    ar.run_arm4(BTINY, data, order, tasks, stream, 'MIR-clean' if mode == 'clean' else 'MIR-orig', 'cpu', rec=rec)
    t, j = 1, 3
    work = mr.new_model(BTINY, 'cpu')
    mc.set_state(work, rec['model'][t])
    snap = mc.get_state(work)
    old, cur = list(tasks[0]), list(tasks[1])
    test_idx = torch.as_tensor(np.flatnonzero(np.isin(data.y_test_np, old + cur)))
    steps, _ = ar.block_future(BTINY, order, stream, t, j, rec['mem_ckpt'][(t, j)], 0)
    clock = mc.Clock('cpu')
    cnt = rec['counts_start'][t]
    own, picks, _ = ar.run_block(BTINY, data, snap, cnt, steps, 'own', None, mode, work, test_idx, old, cur, clock)
    swap, _, _ = ar.run_block(BTINY, data, snap, cnt, steps, 'swap', picks, mode, work, test_idx, old, cur, clock)
    assert own == swap
    rnd, _, _ = ar.run_block(BTINY, data, snap, cnt, steps, 'random', None, mode, work, test_idx, old, cur, clock)
    assert all(set(p.tolist()) <= set(s[1].tolist()) for p, s in zip(picks, steps))
    assert rnd != own or all(set(p.tolist()) == set(s[2].tolist()) for p, s in zip(picks, steps))


def test_block_twins_identical_without_flips(world):
    d, data, split = world
    r = ar.run_a4b(BTINY | dict(flip_p=0.0), data, md.split_by_class(BSPEC, d['y_train']), 0, 'clean', 'cpu')
    for c in r['checkpoints']:
        assert c['twin_disagreement'] == 0.0 and c['twin_main_gap'] == 0.0
        for f in c['futures']:
            assert f['own_identical_steps'] == BTINY['block']
            assert f['scores']['own'] == f['scores']['swap']


def test_block_orig_mode_runs(world):
    d, data, split = world
    r = ar.run_a4b(BTINY, data, md.split_by_class(BSPEC, d['y_train']), 1, 'orig', 'cpu')
    assert r['mode'] == 'orig' and len(r['checkpoints']) == 4


def test_block_record_mismatch_stops(world):
    d, data, split = world
    split_b = md.split_by_class(BSPEC, d['y_train'])
    stream, tasks, order = setup_stream(BTINY, split_b)
    rec = dict(model={}, mem_start={}, counts_start={}, cand={}, rep={}, writes={}, mem_ckpt={}, counts_ckpt={})
    ar.run_arm4(BTINY, data, order, tasks, stream, 'MIR-clean', 'cpu', rec=rec)
    rec['rep'][1][1][0] = rec['rep'][1][1][0][::-1].copy()        # same ids, other order: still a different record
    rec['rep'][1][1][0][0] = [i for i in rec['cand'][1][1][0] if i not in rec['rep'][1][1][0]][0]
    with pytest.raises(RuntimeError, match='public record mismatch'):
        ar.run_block_forks(BTINY, data, order, tasks, stream, rec, 'clean', 'cpu')


# ---- analysis -----------------------------------------------------------------------------------------------------
def s(lo, hi, mean=None, up1=None):
    return dict(boot95=[lo, hi], mean=(lo + hi) / 2 if mean is None else mean,
                boot_upper_one_sided95=hi if up1 is None else up1)


def table(dm, dt, db, op, ratio_lo=0.0):
    p = aa.PRIMARY_READ
    sm = {f'delta_mir:{p}:main': dm, f'delta_match:{p}:main': dt, f'delta_borrow:{p}:main': db,
          f'own_public:{p}:main': op}
    return aa.case_table(sm, dict(boot95=[ratio_lo, 1.0]))


def test_case_table():
    assert table(s(0.004, 0.012), s(0.0025, 0.006), s(0.001, 0.004), s(0.001, 0.01))['case'] == 1
    # match above zero but small, rescued by the share
    assert table(s(0.004, 0.012), s(0.0005, 0.003), s(0.001, 0.004), s(0.001, 0.01), ratio_lo=0.25)['case'] == 1
    assert table(s(0.004, 0.012), s(0.0005, 0.003), s(0.001, 0.004), s(0.001, 0.01), ratio_lo=0.1)['case'] == 3
    # borrowing works, matching small: upper 0.0015 < 0.0025 and < 0.25 * 0.008
    assert table(s(0.004, 0.012), s(-0.001, 0.002, up1=0.0015), s(0.003, 0.01), s(-0.001, 0.01))['case'] == 2
    # matching upper below 0.0025 but not below a quarter of a small MIR effect
    assert table(s(0.001, 0.005), s(-0.001, 0.002, up1=0.0015), s(0.001, 0.004), s(-0.001, 0.01))['case'] == 3
    assert table(s(-0.001, 0.012), s(-0.001, 0.001), s(0.001, 0.004), s(0.001, 0.01))['case'] == 3


def test_gate_and_checks():
    def rec(arm, acc, i):
        return dict(result=dict(final_acc=acc, param_sha256=['p' + arm[:3]], replay_ids_sha256='r' + arm[:3],
                                cand_ids_sha256=None if arm == 'ER' else 'c', memory_sha256='m',
                                buffer_sha256=[arm]))
    g = np.random.default_rng(0)
    recs = {}
    for i in aa.STREAMS:
        base = 0.4 + g.normal(0, 0.01)
        for arm, d in (('ER', 0), ('ER-BN', 0.03), ('MIR-clean', 0.02 + g.normal(0, 0.005)), ('MIR-orig', 0.05)):
            recs[(i, arm)] = rec(arm, base + d, i)
    out = aa.gate(recs)
    assert out['mode'] == 'clean' and out['mir_clean_minus_er']['t95'][0] > 0
    for i in aa.STREAMS:
        recs[(i, 'MIR-clean')]['result']['final_acc'] = recs[(i, 'ER')]['result']['final_acc'] + g.normal(0, 0.01)
    assert aa.gate(recs)['mode'] == 'orig'
    chk = out['checks']
    assert not chk['weights_er_erbn'][0]            # 'pER' vs 'pER-' prefixes differ in this fake record
    assert all(chk['memory_four']) and all(chk['cand_three'])


def test_a4b_analysis_on_runs(world, block_clean):
    d, data, split = world
    recs = [block_clean, ar.run_a4b(BTINY, data, md.split_by_class(BSPEC, d['y_train']), 1, 'clean', 'cpu')]
    old_reads, old_block = aa.READS, ar.A4B['block']
    try:
        aa.READS = tuple(BTINY['reads'])
        ar.A4B['block'] = BTINY['block']
        per_ck = aa.b_checkpoint_values(recs[0]['checkpoints'][0])
    finally:
        aa.READS = old_reads
        ar.A4B['block'] = old_block
    c = recs[0]['checkpoints'][0]
    own = np.mean([f['scores']['own'][s][0]['main'] for f in c['futures'] for s in (0, 1)])
    rnd = np.mean([f['scores']['random'][s][0]['main'] for f in c['futures'] for s in (0, 1)])
    assert per_ck['delta_mir:1:main'] == pytest.approx(own - rnd)
    r = aa.ratio_interval([0.001, 0.002, 0.0015], [0.01, 0.012, 0.008])
    assert r['point'] == pytest.approx(0.0045 / 0.03) and r['boot95'][0] <= r['point'] <= r['boot95'][1]


def test_loaders_refuse_incomplete(tmp_path):
    (tmp_path / 'a4a_c10').mkdir()
    with pytest.raises(ValueError, match='expected 60 arm files'):
        aa.load_a4a(tmp_path / 'a4a_c10', 'c10')
    (tmp_path / 'b').mkdir()
    ar.write_json_gz(tmp_path / 'b' / 'stream_00.json.gz', dict(job='a4b'))
    with pytest.raises(ValueError, match='expected streams 00-14'):
        aa.load_a4b(tmp_path / 'b')


def test_freeze_record_detects_change(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    (root / 'x').mkdir(parents=True)
    (root / 'x' / 'f.py').write_bytes(b'a = 1\r\n')
    fz = tmp_path / 'freeze.json'
    fz.write_text(json.dumps(dict(files={'x/f.py': hashlib.sha256(b'a = 1\n').hexdigest()})))
    monkeypatch.setattr(ar, 'ROOT', root)
    assert ar.freeze_record(fz)['freeze_sha256'] == hashlib.sha256(fz.read_bytes()).hexdigest()
    (root / 'x' / 'f.py').write_bytes(b'a = 2\n')
    with pytest.raises(ValueError, match='does not match'):
        ar.freeze_record(fz)


# ---- the host flow on CPU: jobs, resume, branch condition, A4b, manifests, validation --------------------------------
def test_host_flow_end_to_end(world, tmp_path, monkeypatch):
    d, data, split = world
    root = tmp_path / 'root'
    (root / 'x').mkdir(parents=True)
    (root / 'x' / 'f.txt').write_bytes(b'frozen\n')
    fz = tmp_path / 'addon_freeze.json'
    fz.write_text(json.dumps(dict(files={'x/f.txt': hashlib.sha256(b'frozen\n').hexdigest()})))
    npz = tmp_path / 'syn.npz'
    np.savez(npz, **d)
    info = tmp_path / 'info.json'
    info.write_text(json.dumps(dict(arrays=md.digests(d))))
    for name, value in (('ROOT', root), ('FREEZE', fz), ('DATA_INFO', dict(c10=info, mini=info)),
                        ('A4A', dict(c10=TINY, mini=TINY3)), ('A4B', BTINY)):
        monkeypatch.setattr(ar, name, value)
    monkeypatch.setattr(aa, 'READS', tuple(BTINY['reads']))
    monkeypatch.setattr(aa, 'PRIMARY_READ', 4)
    runs = tmp_path / 'runs'
    for i in range(15):
        for arm in ar.ARMS:
            ar.cmd_a4a(argparse.Namespace(dataset='c10', data=str(npz), out=str(runs / 'a4a_c10'), stream=i, arm=arm,
                                          device='cpu'))
    before = (runs / 'a4a_c10' / 'ER_s00.json.gz').read_bytes()
    ar.cmd_a4a(argparse.Namespace(dataset='c10', data=str(npz), out=str(runs / 'a4a_c10'), stream=0, arm='ER',
                                  device='cpu'))                     # resume: the finished job is kept as it is
    assert (runs / 'a4a_c10' / 'ER_s00.json.gz').read_bytes() == before
    aa.cmd_gate(argparse.Namespace(run=str(runs / 'a4a_c10'), out=str(runs / 'a4b_mode.json')))
    mode = json.loads((runs / 'a4b_mode.json').read_text())['mode']
    for i in range(15):
        ar.cmd_a4b(argparse.Namespace(data=str(npz), out=str(runs / 'a4b_c10'), stream=i,
                                      mode_file=str(runs / 'a4b_mode.json'), device='cpu'))
    ctl.write_manifests(runs, ['a4a_c10', 'a4b_c10'])
    aa.cmd_validate(argparse.Namespace(runs=str(runs)))
    fzs = aa.registered_freeze_sha()
    a4 = aa.analyze_a4a(aa.load_a4a(runs / 'a4a_c10', 'c10', fzs))
    assert a4['checks']['all_pass'] and a4['contrasts']['ER-BN - ER']['final_acc']['n'] == 15
    b = aa.analyze_a4b(aa.load_a4b(runs / 'a4b_c10', fzs))
    assert b['mode'] == mode and b['case_table']['case'] in (1, 2, 3) and b['checkpoints'] == 60
    # a result from another freeze is refused
    fz.write_text(json.dumps(dict(files={})))
    with pytest.raises(ValueError, match='registered A4 freeze'):
        aa.load_a4a(runs / 'a4a_c10', 'c10', aa.registered_freeze_sha())
    # transfer: the laptop side refuses a changed result but refreshes logs and manifests
    buf = io.BytesIO()
    ctl.send_snapshot(runs, buf)
    stage = tmp_path / 'stage'
    with tarfile.open(fileobj=io.BytesIO(buf.getvalue()), mode='r:gz') as tar:
        tar.extractall(stage, filter='data')
    dest = tmp_path / 'local'
    assert ctl.receive_snapshot(stage, dest)['written'] > 60
    (dest / 'a4a_c10' / 'ER_s00.json.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='conflicting result'):
        ctl.receive_snapshot(stage, dest)


def test_addon_budget():
    rows = [dict(experiment='P3-ADDON', stage='a4', stop_time='t', compute_usd=1.2, hours=2.0, price_per_h=0.61)]
    assert ctl.checked_cap([], 'a4') == 2.5
    assert ctl.checked_cap(rows, 'a4') == 1.78               # stage total $3.0 minus max(1.2, 1.22)
    with pytest.raises(ValueError):
        ctl.checked_cap(rows, 'a4', 2.0)
    with pytest.raises(ValueError, match='close the open'):
        ctl.checked_cap(rows + [dict(experiment='P3-ADDON', stop_time=None)], 'a4')
