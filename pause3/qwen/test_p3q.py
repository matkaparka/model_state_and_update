"""Pause3 Qwen 代码的 CPU 单测：用随机初始化的微型 Qwen3（不下载任何权重）与合成角色清单。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3q_model as M  # noqa: E402
import p3q_stream as S  # noqa: E402


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=48, num_hidden_layers=10,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=256,
                      tie_word_embeddings=True)
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    d = tmp_path_factory.mktemp('tiny_qwen3')
    m.save_pretrained(d)
    M.set_determinism()
    return d


def seqs(g, n, lo=5, hi=30):
    return [list(map(int, g.integers(1000, 5000, g.integers(lo, hi)))) for _ in range(n)]


def test_adamw_matches_torch():
    g = torch.Generator().manual_seed(1)
    U = torch.randn(6, 3, generator=g)
    V = torch.randn(3, 5, generator=g)
    st = M.AdState(U.clone(), V.clone(), torch.zeros_like(U), torch.zeros_like(U), torch.zeros_like(V),
                   torch.zeros_like(V), 0)
    pU, pV = torch.nn.Parameter(U.clone()), torch.nn.Parameter(V.clone())
    opt = torch.optim.AdamW([pU, pV], lr=M.LR, betas=(M.BETA1, M.BETA2), eps=M.EPS, weight_decay=0.0,
                            foreach=False)
    for i in range(6):
        gU = torch.randn(6, 3, generator=g) * (3.0 if i % 2 else 0.1)
        gV = torch.randn(3, 5, generator=g) * (3.0 if i % 2 else 0.1)
        M.adamw_step(st, gU.clone(), gV.clone())
        pU.grad, pV.grad = gU.clone(), gV.clone()
        torch.nn.utils.clip_grad_norm_([pU, pV], M.CLIP)
        opt.step()
        assert torch.allclose(st.U, pU.data, rtol=0, atol=1e-7) and torch.allclose(st.V, pV.data, rtol=0, atol=1e-7)
    assert st.step == 6


def test_row_scale_hook():
    g = torch.Generator().manual_seed(2)
    U = torch.randn(4, 2, generator=g)
    z = lambda t: torch.zeros_like(t)  # noqa: E731
    a = M.AdState(U.clone(), z(torch.empty(2, 3)), z(U), z(U), z(torch.empty(2, 3)), z(torch.empty(2, 3)), 0)
    b = a.clone()
    gU, gV = torch.randn(4, 2, generator=g) * 0.1, torch.zeros(2, 3)
    M.adamw_step(a, gU, gV)
    M.adamw_step(b, gU, gV, u_row_scale=torch.tensor([2.0, 0.5, 2.0, 0.5]))
    dA, dB = a.U - U, b.U - U
    assert torch.allclose(dB, dA * torch.tensor([2.0, 0.5, 2.0, 0.5])[:, None], rtol=0, atol=1e-6)   # (U+δ)−U 的 float32 舍入


def test_adapter_zero_init_write_reload(tiny, tmp_path):
    model, ad = M.load_model(str(tiny), 'cpu')
    assert ad.V.shape == (8, 48) and ad.U.shape == (32, 8)
    g = np.random.default_rng(0)
    items = [dict(id=f'x{i}', ids=s, label=i % 2) for i, s in enumerate(seqs(g, 12))]
    panel = M.Panel(items, 'cpu', batch=5)
    st = M.AdState.init(ad, 123)
    assert torch.all(st.U == 0) and abs(float(st.V.std()) * np.sqrt(48) - 1) < 0.3
    m0 = panel.margins(model, ad, st)
    layer = model.model.layers[M.LAYER].mlp
    layer.down_proj = ad.base
    raw = np.zeros(len(items), np.float32)
    with torch.no_grad():
        for idx, (ids, att, last) in panel.chunks:
            z = M.yes_no_logits(model, M.last_hidden(model, ids, att, last))
            raw[idx] = (z[:, 0] - z[:, 1]).numpy()
    layer.down_proj = ad
    assert np.array_equal(m0, raw)                                   # U=0 时与原底座逐位相同
    fd0 = M.frozen_digest(model)
    mbs = [(seqs(g, 8), [1, 1, 1, 1, 0, 0, 0, 0]), (seqs(g, 8), [1, 0, 1, 0, 1, 0, 1, 0])]
    s1, info = M.write(model, ad, st, mbs, 0)
    s1b, _ = M.write(model, ad, st, mbs, 0)
    s2, _ = M.write(model, ad, st, mbs, 1)
    assert s1.step == 2 and st.step == 0 and info['tokens'] == sum(len(x) for mb in mbs for x in mb[0])
    assert s1.digest() == s1b.digest() and s1.digest() != s2.digest()
    assert float(s1.U.abs().sum()) > 0
    assert M.frozen_digest(model) == fd0                             # 写入不碰底座
    m1 = panel.margins(model, ad, s1)
    assert not np.array_equal(m1, m0)
    nxt, _ = M.write(model, ad, s1, mbs, 1)
    torch.save(s1.to_cpu(), tmp_path / 's.pt')
    model2, ad2 = M.load_model(str(tiny), 'cpu')                     # 重载底座与状态
    r = M.AdState.from_cpu(torch.load(tmp_path / 's.pt'), 'cpu')
    assert r.digest() == s1.digest()
    assert np.array_equal(M.Panel(items, 'cpu', batch=5).margins(model2, ad2, r), m1)
    assert M.write(model2, ad2, r, mbs, 1)[0].digest() == nxt.digest()
    assert M.frozen_digest(model2) == fd0
    probes = {'boolq': items[:8], 'wic': items[4:12]}
    R = M.readout(model, ad, s1, probes)
    Ri = M.readout(model, ad, s1, probes, keep_identity=True)
    assert R.shape == (48,)
    for i in range(6):
        assert np.all(np.diff(R[8 * i:8 * i + 8]) >= 0)
        assert np.allclose(np.sort(Ri[8 * i:8 * i + 8]), R[8 * i:8 * i + 8])
    assert np.all(R[16:24] > 0)                                     # 写入后适配器输出范数比为正
    assert np.all(R[8:16] <= 0)                                     # log(p_yes+p_no) ≤ 0


def test_balanced_accuracy():
    c = np.array([1, 1, 0, 1, 0, 0], bool)
    y = np.array([1, 1, 1, 0, 0, 0])
    assert M.balanced_accuracy(c, y) == pytest.approx((2 / 3 + 1 / 3) / 2)


class FakeTok:
    class E:
        def __init__(self, ids):
            self.ids = ids

    def encode_batch(self, texts, add_special_tokens=False):
        return [FakeTok.E([7] * int(t.split('|')[1])) for t in texts]


def make_roles(d: Path):
    rows = {}
    g = np.random.default_rng(5)
    for task in S.TASKS:
        rr = []
        for i in range(1200):
            role = ('write', 'feedback', 'probe', 'eval')[i % 4]
            sub = (None if role != 'eval' else ('quality' if i % 8 < 4 else 'old'))
            n = int(g.integers(5, 40))
            rr.append(dict(id=f'{task}:train:{i:05d}', stage='dev', role=role, sub=sub, group=f'{task}:g{i // 3}',
                           label=int(g.random() < 0.6), prompt=f'p|{n}', prompt_masked=f'p|{max(n - 3, 1)}',
                           n_tokens=n, n_tokens_masked=max(n - 3, 1)))
        rr.append(dict(id=f'{task}:val:00000', stage='blind', role='quality', sub=None, group='b', label=1,
                       prompt='p|3', prompt_masked='p|2', n_tokens=3, n_tokens_masked=2))
        with open(d / f'{task}_items.jsonl', 'w', encoding='utf-8', newline='\n') as f:
            for r in rr:
                f.write(json.dumps(r) + '\n')
        rows[task] = rr
    (d / 'manifest.json').write_text(json.dumps(dict(tasks={t: dict(items_sha256='x') for t in S.TASKS})),
                                     encoding='utf-8')
    return rows


def test_pools_sampling(tmp_path):
    make_roles(tmp_path)
    P = S.Pools(tmp_path, 'dev', FakeTok())
    assert all(r['stage'] == 'dev' for t in S.TASKS for r in P.items[t])          # 盲测不加载
    for task in (S.A, S.B):
        mbs = P.write_batch(task, 1, 0, 0, 3)
        assert len(mbs) == 2 and all(len(mb) == 8 and sum(r['label'] for r in mb) == 4 for mb in mbs)
        groups = [r['group'] for mb in mbs for r in mb]
        assert len(set(groups)) == 16
        assert all(r['role'] == 'write' for mb in mbs for r in mb)
        again = P.write_batch(task, 1, 0, 0, 3)
        assert [r['id'] for mb in again for r in mb] == [r['id'] for mb in mbs for r in mb]
        other = P.write_batch(task, 1, 0, 1000, 3)
        assert [r['id'] for mb in other for r in mb] != [r['id'] for mb in mbs for r in mb]
        warm = P.write_batch(task, 1, 0, 0, 3, warm=True)
        assert [r['id'] for mb in warm for r in mb] != [r['id'] for mb in mbs for r in mb]
        fb = P.feedback_batch(task, 1, 0, 0, 3)
        assert len(fb) == 16 and sum(r['label'] for r in fb) == 8 and all(r['role'] == 'feedback' for r in fb)
        t = S.TASKS[task]
        assert len(P.probes[t]) == 8 and all(r['role'] == 'probe' for r in P.probes[t])
        assert len(P.match[t]) == 128 and sum(r['label'] for r in P.match[t]) == 64
        assert all(r['sub'] == 'quality' for r in P.eval_q[t]) and all(r['sub'] == 'old' for r in P.eval_d[t])
        assert all(len(r['ids']) == r['n_tokens'] for r in P.items[t])


def test_public_history_digest(tmp_path):
    make_roles(tmp_path)
    P = S.Pools(tmp_path, 'dev', FakeTok())
    warm = [(i % 2, P.write_batch(i % 2, 1, 0, 0, i, warm=True)) for i in range(4)]
    batches = {(t, task): P.write_batch(task, 1, 0, 0, t) for t in range(1, 9) for task in (S.A, S.B)}
    acts = {t: (S.A if t % 2 else S.B) for t in range(1, 8)}
    fb = {t: dict(acc=[0.5, 0.6, 0.5, 0.5], ids=[]) for t in range(1, 8)}
    h = S.public_history_digest('m', 1, 0, 8, 42, 0.5, warm, batches, acts, fb)
    fb2 = dict(fb)
    fb2[7] = dict(acc=[0.1, 0.9, 0.1, 0.9], ids=[])                       # 第 7 步反馈在第 10 步才到期
    fb2[6] = dict(acc=[0.1, 0.9, 0.1, 0.9], ids=[])
    assert S.public_history_digest('m', 1, 0, 8, 42, 0.5, warm, batches, acts, fb2) == h
    fb3 = dict(fb)
    fb3[5] = dict(acc=[0.1, 0.9, 0.1, 0.9], ids=[])                       # 第 5 步反馈已到期
    assert S.public_history_digest('m', 1, 0, 8, 42, 0.5, warm, batches, acts, fb3) != h
    acts2 = dict(acts)
    acts2[2] = S.K
    assert S.public_history_digest('m', 1, 0, 8, 42, 0.5, warm, batches, acts2, fb) != h
