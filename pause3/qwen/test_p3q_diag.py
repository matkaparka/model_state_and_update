"""WiC 三臂诊断（p3q_diag.py）的 CPU 单测：随机初始化的微型 Qwen3 与合成角色清单，不下载任何权重。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3q_diag as D  # noqa: E402
import p3q_model as M  # noqa: E402
import p3q_run as R  # noqa: E402
import p3q_stream as S  # noqa: E402
from test_p3q import FakeTok, make_roles, tiny  # noqa: E402,F401


def make_ctx(model_dir, roles_dir):
    ctx = R.Ctx.__new__(R.Ctx)
    M.set_determinism()
    ctx.device, ctx.model_dir, ctx.stage = 'cpu', str(model_dir), 'dev'
    ctx.model, ctx.ad = M.load_model(str(model_dir), 'cpu')
    ctx.pools = S.Pools(roles_dir, 'dev', FakeTok())
    ctx.panels = {t: (M.Panel(ctx.pools.eval_q[t], 'cpu'), M.Panel(ctx.pools.eval_d[t], 'cpu')) for t in S.TASKS}
    return ctx


def test_slot_schedule():
    assert [D.slot_task(s) for s in (1, 2, 39, 40, 41, 64)] == [S.A, S.B, S.A, S.B, S.A, S.B]
    for s in range(1, D.SLOTS + 1):
        assert D.arm_action('keep', s) == S.K
        assert D.arm_action('alt', s) == D.slot_task(s)
        assert D.arm_action('wic_only', s) == (S.B if s % 2 == 0 else S.K)
    assert D.CKPTS == (0, 8, 16, 24, 32, 40, 48, 56, 64)


def test_slot_draw_uses_eligibility_keys(tmp_path):
    make_roles(tmp_path)
    P = S.Pools(tmp_path, 'dev', FakeTok())
    ids = lambda mbs: [r['id'] for mb in mbs for r in mb]  # noqa: E731
    for s in (1, 2, 40):
        mbs, bit = D.slot_draw(P, 101, s, D.slot_task(s))
        assert ids(mbs) == ids(P.write_batch(D.slot_task(s), D.SC, 101, 0, s - 1, warm=True))
        assert bit == S.order_bit(D.SC, 101, 0, -s)
    for s in (41, 64):
        mbs, bit = D.slot_draw(P, 101, s, D.slot_task(s))
        assert ids(mbs) == ids(P.write_batch(D.slot_task(s), D.SC, 101, 0, s - 40))
        assert bit == S.order_bit(D.SC, 101, 0, s - 40)


def test_metric_helpers():
    g = np.random.default_rng(3)
    m = np.round(g.normal(size=60), 1).astype(np.float32)          # 含相等值
    y = (g.random(60) < 0.5).astype(np.int8)
    pos, neg = m[y == 1], m[y == 0]
    brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg])
    assert D.auc_many(m[None], y, np.ones(60))[0] == pytest.approx(brute)
    w = g.integers(0, 3, 60).astype(float)                          # 整数权重 = 复制题目
    rep = np.repeat(np.arange(60), w.astype(int))
    assert D.auc_many(m[None], y, w)[0] == pytest.approx(D.auc_many(m[rep][None], y[rep], np.ones(len(rep)))[0])
    ry, rn = D.recalls(m[None], y, np.ones(60), np.zeros(1))
    assert (ry[0] + rn[0]) / 2 == pytest.approx(D.ba(m, y))
    mm = np.concatenate([g.normal(1, 1, 300), g.normal(-1, 1, 200)])
    yy = np.r_[np.ones(300), np.zeros(200)].astype(np.int8)
    b0 = D.fit_bias(mm[None], yy, np.ones(500))[0]
    b2 = D.fit_bias((mm + 2)[None], yy, np.ones(500))[0]
    assert b2 == pytest.approx(b0 - 2, abs=1e-9)                    # 平移等变
    z = mm + b0
    grad = -D.expit(-z[yy == 1]).mean() + D.expit(z[yy == 0]).mean()
    assert abs(grad) < 1e-9 and abs(b0) < 0.3
    assert D.best_threshold_ba(m, y) >= D.ba(m, y)


def test_run_reproduces_eligibility_path(tiny, tmp_path):                 # noqa: F811
    roles = tmp_path / 'roles'
    roles.mkdir()
    make_roles(roles)
    ctx = make_ctx(tiny, roles)
    out = tmp_path / 'run'
    D.run(ctx, out, 100, 102)
    recs = [json.loads(x) for x in (out / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['prefix'] for r in recs] == [100, 101] and all(r['wic_slots_identical'] for r in recs)
    arrs = np.load(out / 'prefix_100.npz')
    keys = {f'{arm}_{s:02d}_{t}_{k}' for arm in D.ARMS for s in D.CKPTS[1:] for t in S.TASKS for k in D.SETS}
    assert set(arrs.files) == keys
    base = np.load(out / 'base.npz')
    sets = D.eval_sets(ctx)
    st0 = M.AdState.init(ctx.ad, S.init_seed(D.SC, 100))
    assert np.array_equal(base['wic_q'], sets['wic']['q'].margins(ctx.model, ctx.ad, st0))
    elig = []
    for r in recs:
        p = r['prefix']
        alt, wic = r['arms']['alt'], r['arms']['wic_only']
        assert alt['n_writes'] == 64 and wic['n_writes'] == 32
        assert alt['checkpoints']['64']['adam_step'] == 128 and wic['checkpoints']['64']['adam_step'] == 64
        assert wic['checkpoints']['8']['adam_step'] == 8
        # ③ 的第 40 隙 = 资格阶段的预热末；第 64 隙 = 预热后交替写 24 步（同 cmd_eligibility 的代码路径）
        seed, st_w, _, _ = ctx.warmup(D.SC, p)
        assert seed == r['seed'] and alt['checkpoints']['40']['state_sha'] == st_w.digest()
        ev_w = ctx.evaluate(st_w)
        den = {nm: ev_w[f'_den_{nm}'] for nm in ('A', 'B')}
        st = st_w
        for t in range(1, R.T + 1):
            act = R.pol('alt', t)
            st, _ = ctx.write(st, ctx.pools.write_batch(act, D.SC, p, 0, t), S.order_bit(D.SC, p, 0, t))
        assert alt['checkpoints']['64']['state_sha'] == st.digest()
        assert wic['checkpoints']['64']['state_sha'] != st.digest()
        elig.append(dict(prefix=p, warm=R.scalars(ev_w),
                         policies=dict(alt=dict(final=R.scalars(ctx.evaluate(st, den))))))
    ep = tmp_path / 'elig.jsonl'
    ep.write_text(''.join(json.dumps(e) + '\n' for e in elig), encoding='utf-8')
    D.cmd_analyze(SimpleNamespace(run=str(out), boot=20, eligibility=str(ep)))
    res = json.loads((out / 'analysis.json').read_text(encoding='utf-8'))
    rp = res['reproduction']
    assert rp['available'] and rp['n_values'] == 2 * 14 and rp['exact_equal'] == rp['n_values']
    assert set(res['decision']) >= {'branch1_interference', 'branch2_bias_not_ranking', 'branch3_end_combination'}
    assert res['adam_steps'] == {'wic_only': [64], 'alt': [128]}
    q = res['quantities']
    assert q['wic_only_gain_B'] == pytest.approx(res['curves']['wic_only']['64']['wic']['q'] - res['keep']['wic']['q'])
    for k in ('wic_only_gain_B', 'alt_d_B', 'keep_cal_gain_B'):
        lo, hi = res['ci95'][k]
        assert lo <= hi
    D.run(ctx, out, 100, 102)                                       # 已完成的前缀不重跑
    assert len((out / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()) == 2
