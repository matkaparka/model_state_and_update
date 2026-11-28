"""第三轮（BoolQ × AG News）的 CPU 单测：微型随机 Qwen3、合成角色清单；建清单的测试用真实 tokenizer（找不到则跳过）。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3q_ag as G  # noqa: E402
import p3q_ag_data as AD  # noqa: E402
import p3q_model as M  # noqa: E402
import p3q_stream as S  # noqa: E402
from test_p3q import FakeTok, make_roles, tiny  # noqa: E402,F401


class FakeTokAG:
    class E:
        def __init__(self, ids):
            self.ids = ids

    def encode_batch(self, texts, add_special_tokens=False):
        return [FakeTokAG.E([1000 + ord(c) % 500 for c in t]) for t in texts]


def make_ag_roles(d: Path, n: int = 240):
    d.mkdir(parents=True, exist_ok=True)
    roles = (('write', None), ('feedback', None), ('eval', 'quality'), ('eval', 'old'), ('probe', None))
    with open(d / 'agnews_items.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for i in range(n):
            role, sub = roles[i % len(roles)]
            f.write(json.dumps(dict(id=f'agnews:train:{i:06d}', task='agnews', src='train', src_idx=i,
                                    text=f'item {i} topic {i % 4}', label=i % 4, group=f'agnews:g{i // 2}',
                                    stage='dev', role=role, sub=sub, n_tokens=10)) + '\n')
        f.write(json.dumps(dict(id='agnews:test:000000', task='agnews', src='test', src_idx=0, text='x', label=0,
                                group='b', stage='blind', role='quality', sub=None, n_tokens=5)) + '\n')
    (d / 'manifest.json').write_text('{}\n', encoding='utf-8')


def real_tokenizer():
    for p in (os.environ.get('P3Q_MODEL', ''), 'E:/research/pause2/models/qwen3_0.6b_base'):
        if p and (Path(p) / 'tokenizer.json').exists():
            return Path(p) / 'tokenizer.json'
    return None


def test_rotation_is_a_latin_square():
    for c in range(4):
        assert sorted(AD.correct_letter(c, r) for r in range(4)) == [0, 1, 2, 3]
    for r in range(4):
        lines = AD.options(r).split('\n')
        assert [x[:2] for x in lines] == ['A.', 'B.', 'C.', 'D.']
        for c in range(4):
            assert lines[AD.correct_letter(c, r)].endswith(AD.NAMES[c])


def test_category_scores_cancel_letter_bias():
    g = np.random.default_rng(0)
    s_true = g.normal(size=(50, 4))
    bias = np.array([3.0, -1.0, 0.5, 0.0])
    z = np.empty((50, 4, 4))
    for r in range(4):
        for j in range(4):
            z[:, r, j] = s_true[:, (j + r) % 4] + bias[j]
    assert np.allclose(G.cat_scores(z), s_true + bias.mean())
    y = s_true.argmax(1)
    assert G.ag_correct(G.cat_scores(z)[None], y).all()
    d = G.letter_diag(z, y)
    assert d['letter_share'][0] > 0.25                                  # 偏好字母 A
    assert d['per_arrangement_acc'] < 1.0 and d['rotation_consistent'] < 1.0


def test_fit_bias_multi():
    g = np.random.default_rng(1)
    y = g.integers(0, 4, 400)
    s = g.normal(size=(400, 4)) + 1.5 * np.eye(4)[y] + np.array([1.0, 0.0, -0.5, 0.2])
    w = g.integers(1, 3, 400).astype(float)
    b = G.fit_bias_multi(s, y, w)
    assert b[0] == 0
    a = np.array([w[i] / w[y == y[i]].sum() for i in range(400)])
    z = s + b
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    grad = ((p - np.eye(4)[y]) * a[:, None]).sum(0)
    assert np.abs(grad).max() < 1e-9
    v = np.array([0.3, -2.0, 1.0, 0.7])
    b2 = G.fit_bias_multi(s + v, y, w)
    assert np.allclose(b2, b - (v - v[0]), atol=1e-7)                  # 平移等变（b_0 = 0 定尺度）


def test_ag_write_batch(tmp_path):
    make_ag_roles(tmp_path)
    P = G.AGPools(tmp_path, 'dev', FakeTokAG(), n_per_class=dict(q=6, d=6, fb=6))
    assert all(len(P.sets[k]) == 24 for k in G.SETS)
    assert all(r['stage'] == 'dev' for k in G.SETS for r in P.sets[k])
    mbs = P.write_batch(G.SC, 3, 0, 5)
    assert len(mbs) == 2 and all(len(mb) == 8 for mb in mbs)
    for mb in mbs:
        assert sorted(x['label'] for x in mb) == [0, 0, 1, 1, 2, 2, 3, 3]
        assert sorted(x['target'] for x in mb) == [0, 0, 1, 1, 2, 2, 3, 3]
        for x in mb:
            assert x['target'] == AD.correct_letter(x['label'], x['arrangement'])
    assert len({x['group'] for mb in mbs for x in mb}) == 16
    again = P.write_batch(G.SC, 3, 0, 5)
    key = lambda m: [(x['id'], x['arrangement']) for mb in m for x in mb]  # noqa: E731
    assert key(again) == key(mbs) and key(P.write_batch(G.SC, 3, 0, 6)) != key(mbs)


def test_ag_build_small(tmp_path):
    tp = real_tokenizer()
    if tp is None:
        pytest.skip('real tokenizer not available')
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw = tmp_path / 'raw' / 'ag_news'
    raw.mkdir(parents=True)
    meta = {b'huggingface': json.dumps({'info': {'features': {'label': {'names': list(AD.NAMES)}}}}).encode()}
    train = [f'Story number {i} about subject {i % 4} with some distinct words w{i} x{i} y{i} z{i}.' for i in range(24)]
    train[5] = train[4]                                                  # 完全重复
    test = ['A test story that also appears in training almost verbatim today.', 'Another unrelated test item.']
    train[7] = 'A test story that also appears in training almost verbatim today!'   # 与 test 近重复
    for name, texts in (('train', train), ('test', test)):
        t = pa.table({'text': texts, 'label': [i % 4 for i in range(len(texts))]}).replace_schema_metadata(meta)
        pq.write_table(t, raw / f'{name}-00000-of-00001.parquet')
    out = tmp_path / 'roles'
    AD.build(tmp_path / 'raw', out, tp, expected_sha=None)
    rows = [json.loads(x) for x in (out / 'agnews_items.jsonl').read_text(encoding='utf-8').splitlines()]
    assert {r['stage'] for r in rows if r['src'] == 'test'} == {'blind'}
    assert not any(r['src'] == 'train' and r['src_idx'] == 7 for r in rows)
    g4 = [r['group'] for r in rows if r['src'] == 'train' and r['src_idx'] in (4, 5)]
    assert len(g4) == 2 and g4[0] == g4[1]
    man = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert man['tasks']['agnews']['train_removed_connected_to_blind'] == 1 and man['letter_ids'] == [362, 425, 356, 422]


def test_run_tiny_four_arms(tiny, tmp_path):                             # noqa: F811
    rb, ra = tmp_path / 'bq', tmp_path / 'ag'
    rb.mkdir()
    make_roles(rb)
    make_ag_roles(ra)
    ctx = G.AGCtx.__new__(G.AGCtx)
    M.set_determinism()
    ctx.device = 'cpu'
    ctx.model, ctx.ad = M.load_model(str(tiny), 'cpu')
    ctx.bq = S.Pools(rb, 'dev', FakeTok())
    ctx.ag = G.AGPools(ra, 'dev', FakeTokAG(), n_per_class=dict(q=6, d=6, fb=6))
    seqs = [r['ids'] for r in ctx.bq.eval_q['boolq'][:8]]
    labels = [r['label'] for r in ctx.bq.eval_q['boolq'][:8]]
    st = M.AdState.init(ctx.ad, 5)
    M.load_state(ctx.ad, st)
    l0 = M.batch_loss(ctx.model, ctx.ad, seqs, labels)
    l1 = M.batch_loss(ctx.model, ctx.ad, seqs, [0 if y == 1 else 1 for y in labels], cand=(M.YES, M.NO))
    assert torch.equal(l0, l1)                                         # 通用候选路径与 yes/no 路径一致
    out = tmp_path / 'run'
    G.run(ctx, out, 0, 2)
    recs = [json.loads(x) for x in (out / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['prefix'] for r in recs] == [0, 1] and all(r['shared_slots_identical'] for r in recs)
    for r in recs:
        a = r['arms']
        assert (a['onlyA']['n_writes'], a['onlyB']['n_writes'], a['alt']['n_writes']) == (32, 32, 64)
        assert a['alt']['checkpoints']['64']['adam_step'] == 128 and a['onlyB']['checkpoints']['16']['adam_step'] == 16
        assert {w['task'] for w in a['onlyA']['writes']} == {'A'} and {w['task'] for w in a['onlyB']['writes']} == {'B'}
    z = np.load(out / 'prefix_0.npz')
    assert set(z.files) == {f'{arm}_{s:02d}_{k}' for arm in G.ARMS for s in G.CKPTS[1:]
                            for k in ('boolq_q', 'boolq_d', 'agnews_q', 'agnews_d')}
    assert z['alt_64_agnews_q'].shape == (24, 4, 4)
    G.cmd_analyze(SimpleNamespace(run=str(out), boot=30, diag_base=str(tmp_path / 'none.npz')))
    res = json.loads((out / 'analysis.json').read_text(encoding='utf-8'))
    assert res['verdicts']['eligibility_dev_screen'] in ('PASS', 'FAIL', 'UNDECIDED')
    assert set(res['verdicts']['C2_policies']) == set(G.ARMS)
    assert res['consistency']['adam_steps'] == {'onlyA': [64], 'onlyB': [64], 'alt': [128]}
    for k in ('G_A', 'G_B', 'H_A', 'H_B', 'd_A_onlyA', 'd_B_alt'):
        assert res['ci95'][k][0] <= res['ci95'][k][1]
    G.run(ctx, out, 0, 2)                                               # 已完成的前缀不重跑
    assert len((out / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()) == 2
