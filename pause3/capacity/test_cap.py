"""限容量知识写入的 CPU 单测：槽表手算（RUN_PLAN.md 第 4 节第 7 项）、真实路由钩子上的平局与次优接手、E1 公式、
区间，以及微型随机 Qwen3 上的整前缀冒烟（需要真实 tokenizer 与角色清单，找不到就跳过；CAP_SKIP_SLOW=1 也跳过）。"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_core as C  # noqa: E402
import cap_analysis as A  # noqa: E402
from cap_data import group_of, locate  # noqa: E402


def unit(d, i, extra=None):
    v = torch.zeros(d)
    v[i] = 1.0
    if extra:
        for j, x in extra.items():
            v[j] = x
    return v / v.norm()


def full_table(d=16, answer='a'):
    """64 facts, 8 per group, inserted group by group; fact g:k sits at phys 8g+k with seq 8g+k."""
    t = C.SlotTable(d)
    items, ent = [], {}
    for g in range(C.GROUPS):
        for k in range(C.PER_GROUP):
            u = f'f{g}_{k}'
            items.append(C.Item(u, (f's{g}_{k}', 'r'), answer, g))
            ent[u] = (unit(d, (g * 8 + k) % d), torch.full((d,), float(g * 8 + k)), 0.9)
    t, plan = t.install(items, ent)
    return t, plan


# ---- data rules ------------------------------------------------------------------------------------------------------
def test_group_rule():
    for s, r in (('Q42', 'P31'), ('Q1', 'P17'), ('Q99999', 'P569')):
        want = int.from_bytes(hashlib.sha256(f'cap1|{s}|{r}'.encode('utf-8')).digest()[:8], 'big') % 8
        assert group_of(s, r) == want


def test_locate():
    assert locate('Who founded Acme Corp?', 'Acme Corp') == (12, 21)
    assert locate(' who founded acme corp? ', 'Acme Corp') == (12, 21)
    assert locate('Is Paris in Paris?', 'Paris') is None
    assert locate('Who founded it?', 'Acme') is None
    assert locate('aaa', 'aa') is None                 # overlapping occurrences count


# ---- placement ---------------------------------------------------------------------------------------------------------
def test_preload_places_groups_in_order():
    t, plan = full_table()
    assert t.n_live() == 64 and t.next_seq == 64
    for p, m in enumerate(t.meta):
        assert m.group == p // 8 and m.seq == p
    K, V, T, order = t.route()
    assert order == list(range(64)) and K.shape == (64, 16)


def test_concentrated_arrival_evicts_whole_group():
    t, _ = full_table()
    batch = [C.Item(f'n{i}', (f'new{i}', 'r'), 'b', 3) for i in range(8)]
    plan = t.plan(batch)
    assert [p.phys for p in plan] == list(range(24, 32))
    assert [p.evicted for p in plan] == [f'f3_{k}' for k in range(8)]
    assert [p.seq for p in plan] == list(range(64, 72))
    t2, _ = t.install(batch, {f'n{i}': (unit(16, i), torch.ones(16), 0.95) for i in range(8)})
    assert t2.n_live() == 64 and {m.uid for m in t2.meta[24:32]} == {f'n{i}' for i in range(8)}
    assert t2.meta[:24] == t.meta[:24] and t2.meta[32:] == t.meta[32:]
    with pytest.raises(C.PlanError):
        t.plan(batch + [C.Item('n8', ('new8', 'r'), 'b', 3)])


def test_free_slots_first_then_oldest():
    t = C.SlotTable(8)
    items = [C.Item(f'o{k}', (f'o{k}', 'r'), 'a', 0) for k in range(6)]
    t, _ = t.install(items, {it.uid: (unit(8, 0), torch.zeros(8), 0.9) for it in items})
    batch = [C.Item(f'n{k}', (f'n{k}', 'r'), 'b', 0) for k in range(3)]
    plan = t.plan(batch)
    assert [(p.phys, p.evicted) for p in plan] == [(0, 'o0'), (6, None), (7, None)]
    assert [p.seq for p in plan] == [6, 7, 8]


def test_same_key_revision_and_dedup():
    t, _ = full_table()
    batch = [C.Item('rev', ('s1_2', 'r'), 'new answer', 1),       # fact f1_2 at phys 10 gets a new version
             C.Item('dup', ('s2_4', 'r'), 'a', 2),                # same key, same answer as f2_4: nothing changes
             C.Item('n1', ('fresh', 'r'), 'b', 1)]
    plan = {p.uid: p for p in t.plan(batch)}
    assert plan['rev'].kind == 'revise' and plan['rev'].phys == 10 and plan['rev'].evicted == 'f1_2'
    assert plan['dup'].kind == 'dedup' and plan['dup'].seq is None
    assert plan['n1'].phys == 8 and plan['n1'].evicted == 'f1_0'   # oldest of group 1 that is not reserved
    assert plan['rev'].seq == 64 and plan['n1'].seq == 65
    ent = {'rev': (unit(16, 3), torch.zeros(16), 0.92), 'n1': (unit(16, 4), torch.zeros(16), 0.93)}
    t2, _ = t.install(batch, ent)
    assert t2.meta[10].uid == 'rev' and t2.meta[10].seq == 64 and t2.next_seq == 66
    assert t2.meta[20] == t.meta[20]
    with pytest.raises(C.PlanError):
        t.plan([C.Item('x', ('k', 'r'), 'a', 0), C.Item('y', ('k', 'r'), 'b', 0)])


def test_failed_install_rolls_back_and_retries():
    t, _ = full_table()
    before = t.digest()
    batch = [C.Item('n0', ('n0', 'r'), 'b', 5)]
    calls = []

    def flaky(seed):
        calls.append(seed)
        if len(calls) == 1:
            raise RuntimeError('simulated compile failure')
        return {'n0': (unit(16, 7), torch.ones(16), 0.91)}, {}

    t2, plan, _, _, attempt = C.install_with_retry(t, batch, flaky, seed=1234)
    assert attempt == 1 and calls == [1234, 1234] and t.digest() == before and t2.meta[40].uid == 'n0'

    def broken(seed):
        raise RuntimeError('always fails')
    with pytest.raises(RuntimeError):
        C.install_with_retry(t, batch, broken, seed=1)
    assert t.digest() == before


def test_snapshot_round_trip_and_route_order():
    t, _ = full_table()
    t2, _ = t.install([C.Item('n0', ('n0', 'r'), 'b', 0)], {'n0': (unit(16, 1), torch.ones(16), 0.9)})
    data = t2.to_bytes()
    t3 = C.SlotTable.from_bytes(data)
    assert t3.digest() == t2.digest() == hashlib.sha256(data).hexdigest()
    assert t3.route()[3] == list(range(1, 64)) + [0]               # phys 0 now holds the newest fact
    assert t2.tensor_bytes() == 64 * (2 * 16 + 1) * 4
    assert C.SlotTable(1024).tensor_bytes() == 524544


# ---- the real routing hook -------------------------------------------------------------------------------------------------
def hooked(d):
    for sub in ('self_observation_008', 'reversal_pilot_009', 'key_thresholds_010', 'editor_compare_011',
                'field_prefix_ablation_012'):
        p = str(HERE.parents[1] / 'pause2' / 'experiments' / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from fp_core import FPEditor
    from rv_editor import LocalCfg

    class Ident(nn.Module):
        def forward(self, x):
            return x
    root = nn.Module()
    root.model = nn.Module()
    root.model.layers = nn.ModuleList([Ident() for _ in range(9)])
    wm = types.SimpleNamespace(model=root, extra={})
    ed = FPEditor(LocalCfg(mode='route', layers=(8,), tau=0.9, massive=200.0, probe_margin=0.02))
    ed.mu = torch.zeros(d)
    ed.attach(wm)
    return root, wm


def fire(root, wm, table, h):
    K, V, T, order = table.route()
    wm.extra = {'route_k': K, 'route_v': V, 'route_t': T}
    out = root.model.layers[8](h.view(1, 1, -1).clone())
    return (out - h.view(1, 1, -1))[0, 0]


def test_exact_tie_goes_to_the_newest():
    d = 16
    root, wm = hooked(d)
    t = C.SlotTable(d)
    items = [C.Item('old', ('a', 'r'), 'x', 0), C.Item('new', ('b', 'r'), 'y', 0)]
    t, _ = t.install(items, {'old': (unit(d, 0), unit(d, 1), 0.9), 'new': (unit(d, 0), unit(d, 2), 0.9)})
    assert torch.equal(fire(root, wm, t, 3 * unit(d, 0)), unit(d, 2))


def test_runner_up_takes_over_when_the_winner_is_evicted():
    d = 16
    root, wm = hooked(d)
    t = C.SlotTable(d)
    items = [C.Item('win', ('w', 'r'), 'x', 0)] + [C.Item(f'fill{k}', (f'f{k}', 'r'), 'x', 0) for k in range(7)] \
        + [C.Item('second', ('s', 'r'), 'y', 1)]
    ent = {'win': (unit(d, 0), unit(d, 5), 0.9), 'second': (unit(d, 0, {1: 0.3}), unit(d, 6), 0.9)}
    ent.update({f'fill{k}': (unit(d, 8 + k), torch.zeros(d), 0.9) for k in range(7)})
    t, _ = t.install(items, ent)
    h = 3 * unit(d, 0)
    assert torch.equal(fire(root, wm, t, h), unit(d, 5))
    t2, plan = t.install([C.Item('n', ('n', 'r'), 'z', 0)], {'n': (unit(d, 15), torch.zeros(d), 0.9)})
    assert plan[0].evicted == 'win'
    assert torch.equal(fire(root, wm, t2, h), unit(d, 6))
    t3 = t2.copy()
    t3.T[8] = 0.99                      # above the runner-up's similarity (about 0.958): nothing fires
    assert torch.equal(fire(root, wm, t3, h), torch.zeros(d))


# ---- E1 and intervals --------------------------------------------------------------------------------------------------------
def test_e1_bounds_by_hand():
    mu0, mu1 = np.array([0.0, 0.04, 0.0]), np.array([0.0, 0.0, 0.04])
    G = np.stack([np.repeat(mu0[:, None], 4, 1), np.repeat(mu1[:, None], 4, 1)])
    r = A.e1(G)
    assert abs(r['M_hat'] - 0.02) < 1e-12 and abs(r['UB'] - 0.02) < 1e-12 and abs(r['LB'] - 0.02) < 1e-12
    assert r['verified_reversal'] and not r['unsettled']
    G2 = G.copy()
    G2[0, 1, 0] = 0.0                   # A only ties KEEP in future 0 (state 0): the split scored on 0-1 fails,
    r2 = A.e1(G2)                       # the split scored on 2-3 still verifies
    assert r2['verified_reversal'] and r2['picks'][0] == ('A', 'B') and not r2['unsettled']
    flat = np.zeros((2, 3, 4))
    r3 = A.e1(flat)
    assert r3['UB'] == 0 and r3['LB'] == 0 and not r3['verified_reversal']


def test_fact_acc_reads_the_protection_bits():
    items = [('u1', 'r', 'q1'), ('u1', 'p', 'q1p'), ('u2', 'r', 'q2')]
    acc, prot = A.fact_acc(items, '10' + '1' + '1101')
    assert acc == {'u1': 0.5, 'u2': 1.0} and prot == [True, True, False, True]
    with pytest.raises(ValueError):
        A.fact_acc(items, '10')


def test_simultaneous_intervals_cover_the_mean():
    X = np.random.default_rng(3).normal(size=(30, 3))
    m, lo, hi, c, se = A.simultaneous(X, 2000)
    assert np.all(lo < m) and np.all(m < hi) and c > 1.9
    assert A.verdict_ge(0.03, 0.05, 0.02) == 'PASS' and A.verdict_ge(0.0, 0.01, 0.02) == 'FAIL'
    assert A.verdict_le(0.01, 0.04, 0.05) == 'PASS' and A.verdict_le(0.06, 0.08, 0.05) == 'FAIL'
    assert A.verdict_le(0.03, 0.06, 0.05) == 'UNDECIDED'


# ---- tiny model, whole prefix ----------------------------------------------------------------------------------------------------
def real_model_dir():
    for p in (os.environ.get('CAP_MODEL'), 'E:/research/pause2/models/qwen3_0.6b_base', '/workspace/models/qwen3_0.6b_base'):
        if p and (Path(p) / 'tokenizer.json').exists():
            return Path(p)
    return None


@pytest.mark.skipif(os.environ.get('CAP_SKIP_SLOW') == '1', reason='slow test skipped')
def test_tiny_prefix_end_to_end(tmp_path, monkeypatch):
    src = real_model_dir()
    roles = Path(os.environ.get('CAP_ROLES') or HERE / 'data' / 'roles')
    if src is None or not (roles / 'roles_dev.json.gz').exists():
        pytest.skip('real tokenizer or role lists not available')
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=48, num_hidden_layers=10,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True)
    tiny = tmp_path / 'tiny'
    Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tiny)
    for n in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        if (src / n).exists():
            shutil.copy(src / n, tiny / n)
    import cap_run as R
    monkeypatch.setenv('CAP_SCREEN_MAX', '96')
    env = R.Env(tiny, roles, 'cpu', small=64)
    env.roles = {'dev-00': dict(env.roles['dev-00'])}
    env.roles['dev-00']['futures'] = env.roles['dev-00']['futures'][:2]
    rec = R.run_prefix(env, 'dev-00', checks_all_branches=False, log=lambda *a, **k: None)
    c = rec['checks']
    assert c['empty_table_equals_base'] and c['public_history_identical']
    assert all(v['bytes_equal'] and v['rerun_identical'] for v in c['keep'].values())
    assert all(x['digest_equal'] and x['eval_identical'] for x in c['reload_reproduces_next_write'])
    assert c['compile_reproducible']['bitwise']
    assert len(rec['states']['0']['R']) == 24
    for s in ('0', '1'):
        for a in ('A', 'B'):
            ev = [p for p in rec['states'][s]['branches'][a]['plan'] if p[3]]
            assert len(ev) == 8
    stats = A.prefix_stats(rec)
    assert stats['G'].shape == (2, 3, 2)
    res = A.analyze({'dev-00': rec, 'dev-01': rec}, n_boot=50)
    assert res['checks_all_ok'] and res['eligibility']['verdict'] in ('PASS', 'FAIL', 'UNDECIDED')
