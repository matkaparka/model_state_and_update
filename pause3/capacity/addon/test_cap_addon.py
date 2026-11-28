"""CPU tests for A2/A3 (capacity/addon/PLAN_A23.md §5). The tiny-model test needs the real tokenizer and is skipped
when it is missing or CAP_SKIP_SLOW=1.

  python -m pytest -q test_cap_addon.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
CAP = HERE.parent
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(HERE))
import cap_a23_analysis as AN  # noqa: E402
import cap_analysis as A  # noqa: E402
import cap_core as CC  # noqa: E402
import cap_data as CD  # noqa: E402
import cap_roles_addon as RA  # noqa: E402


def roles(kind):
    return CD.read_gz(HERE / f'roles_{kind}' / 'roles_dev.json.gz')['prefixes']


@pytest.mark.skipif(not (HERE / 'roles_a2' / 'manifest.json').exists(), reason='addon role lists not built')
def test_role_lists_and_audit():
    for kind in ('a2', 'a3'):
        m = json.loads((HERE / f'roles_{kind}' / 'manifest.json').read_text(encoding='utf-8'))
        for n, hsh in m['files'].items():
            assert CD.sha(HERE / f'roles_{kind}' / n) == hsh, n
        assert m['addon_audit']['all_ok'] and m['addon_audit']['first_batch_rebuild_identical']
        assert all(v == 0 for v in m['overlaps'].values())
    a2 = roles('a2')
    assert sorted(a2) == RA.A2_PREFIXES
    for name, p in a2.items():
        gx = sorted(p['facts'][u]['group'] for u in p['first']['X'])
        gy = sorted(p['facts'][u]['group'] for u in p['first']['Y'])
        assert gx == [0, 0, 1, 1, 2, 2, 3, 3] and gy == [4, 4, 5, 5, 6, 6, 7, 7]
        a, b = (p['first']['X'], p['first']['Y']) if CD.h('cap1-ab', name) % 2 == 0 else (p['first']['Y'], p['first']['X'])
        assert p['first']['A'] == a and p['first']['B'] == b and len(p['futures']) == 4
        ev = RA.eviction_lists(p)
        assert len(ev['A']) == len(ev['B']) == 8 and not set(ev['A']) & set(ev['B'])
        g, half = RA.a2_bucket(name)
        assert all(CD.h('cap1-prot', c['nq']) % 64 == g and CD.h('cap1-addon-prot', c['nq']) % 2 == half
                   for c in p['protection'])


@pytest.mark.skipif(not (HERE / 'roles_a3' / 'manifest.json').exists(), reason='addon role lists not built')
def test_a3_eight_futures_extend_the_four():
    a3 = roles('a3')
    assert sorted(a3) == RA.A3_PREFIXES
    for name, p in list(a3.items())[:4]:
        assert len(p['futures']) == 8
        for j, fu in enumerate(p['futures']):
            drawn = [u for u in sorted(p['pool8'], key=lambda u: CD.h('cap1-future', name, j, u))[:CD.N_DRAW]]
            assert fu['drawn'] == drawn and fu['j'] == j
        assert all(CD.h('cap1-prot', c['nq']) % 64 == 32 + int(name[-2:]) for c in p['protection'])


def test_degrade_changes_only_one_half():
    import cap_a2 as A2
    d = 8
    t = CC.SlotTable(d)
    items, ent = [], {}
    for g in range(8):
        for k in range(8):
            u = f'f{g}_{k}'
            items.append(CC.Item(u, (u, 'r'), 'a', g))
            ent[u] = (torch.randn(d), torch.randn(d), 0.9)
    t, _ = t.install(items, ent)
    left = A2.degrade(t, A2.LEFT, 0.3)
    assert left.catalog() == t.catalog() and torch.equal(left.K, t.K) and torch.equal(left.T, t.T)
    assert torch.allclose(left.V[:32], t.V[:32] * 0.3) and torch.equal(left.V[32:], t.V[32:])
    right = A2.degrade(t, A2.RIGHT, 0.3)
    assert torch.equal(right.V[:32], t.V[:32]) and left.digest() != right.digest() != t.digest()


def make_rows(n_prefix=8, rng=None):
    """Synthetic selector rows: feature 0 of the row says whether this batch's half is the degraded one."""
    rng = rng or np.random.default_rng(0)
    rows = []
    for i in range(n_prefix):
        for s in (0, 1):
            good = 1 if (i + s) % 2 == 0 else 2                 # A good in one state, B in the other
            mu = np.array([0.5, 0.5 + (0.03 if good == 1 else -0.01), 0.5 + (0.03 if good == 2 else -0.01)])
            fA = [1.0 if good == 1 else -1.0] + rng.normal(0, 0.1, 5).tolist()
            fB = [1.0 if good == 2 else -1.0] + rng.normal(0, 0.1, 5).tolist()
            rows.append(dict(prefix=f'p{i}', s=s, fA=fA, fB=fB, yA=mu[1] - mu[0], yB=mu[2] - mu[0], mu=mu))
    return rows


def test_selector_rule_and_alpha():
    rows = make_rows()
    names = sorted({r['prefix'] for r in rows})
    alpha = AN.pick_alpha(rows, names)
    model = AN.fit(rows, alpha)
    assert all(AN.choose(model, r) == int(np.argmax(r['mu'])) for r in rows)
    assert AN.value(rows, model) == pytest.approx(0.53)

    class Flat:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.array([self.v])
    assert AN.choose(Flat(-0.01), rows[0]) == 0 and AN.choose(Flat(0.02), rows[0]) == 1      # ties go to A


def test_folds_split_evenly_and_fixed():
    names = [f'dev-{i:02d}' for i in range(48, 64)]
    f = AN.folds(names)
    assert len(f[0]) == len(f[1]) == 8 and not set(f[0]) & set(f[1]) and AN.folds(names[::-1]) == f


def test_a3_path_on_first_batch_records():
    run = CAP / 'runs' / 'cap_dev1'
    if not list(run.glob('prefix_*.json.gz')):
        pytest.skip('first-batch records not present')
    res = AN.a3_summary(run)
    assert res['e1']['0.001']['verdict'] == 'STOP' and res['extra']['n_prefixes'] == 8
    assert res['extra']['detection_rate_upper95'] == pytest.approx(1 - 0.05 ** (1 / 8))


# ---- tiny random Qwen3 with the real tokenizer ---------------------------------------------------------------------------
def real_model_dir():
    for p in (os.environ.get('CAP_MODEL'), 'E:/research/pause2/models/qwen3_0.6b_base', '/workspace/models/qwen3_0.6b_base'):
        if p and (Path(p) / 'tokenizer.json').exists():
            return Path(p)
    return None


@pytest.mark.skipif(os.environ.get('CAP_SKIP_SLOW') == '1', reason='slow test skipped')
def test_tiny_a2_prefix_end_to_end(tmp_path, monkeypatch):
    src = real_model_dir()
    if src is None or not (HERE / 'roles_a2' / 'roles_dev.json.gz').exists():
        pytest.skip('real tokenizer or A2 role list not available')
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
    import cap_a2 as A2
    import cap_run as R
    monkeypatch.setenv('CAP_SCREEN_MAX', '96')
    env = R.Env(tiny, HERE / 'roles_a2', 'cpu', small=64)
    name = 'dev-48'
    env.roles = {name: dict(env.roles[name])}
    env.roles[name]['futures'] = env.roles[name]['futures'][:2]
    rec = A2.run_prefix_a2(env, name, 0.3, first_prefix=False, log=lambda *a, **k: None)
    c = rec['checks']
    assert c['empty_table_equals_base'] and c['compile_reproducible']['bitwise']
    assert c['public_history_identical_disjoint'] and c['public_history_identical_targeted']
    for cond in A2.CONDITIONS:
        assert rec['conditions'][cond]['evict_overlap'] == 0
        assert all(v['bytes_equal'] and v['rerun_identical'] for v in c[f'keep_{cond}'].values())
        assert all(x['digest_equal'] and x['eval_identical'] for x in c[f'reload_{cond}'])
        assert len(rec['conditions'][cond]['states']['0']['R']) == 24
    t = rec['conditions']['targeted']
    assert t['twin_digest'][0] != t['twin_digest'][1]
    recs = {f'dev-{48 + i}': rec for i in range(4)}
    for cond in A2.CONDITIONS:
        assert AN.e1_summary(recs, cond)['verdict'] in ('STOP', 'GO_E2', 'UNDECIDED')
    e = AN.e2(recs, 'targeted')
    assert set(e['means']) == {'real', 'swapped', 'public', 'best_shared'} and e['costs']['real'] > e['costs']['public']
    assert AN.a2_checks(recs)['all_ok']
    # calibration on one first-batch prefix
    first = CD.read_gz(CAP / 'data' / 'roles' / 'roles_dev.json.gz')['prefixes']
    monkeypatch.setattr(A2, 'CAL_PREFIXES', ['dev-00'])
    cal = A2.calibrate(env, first, log=lambda *a, **k: None)
    assert cal['factor'] in A2.GRID and set(cal['mean_drop']) == {str(x) for x in A2.GRID}
