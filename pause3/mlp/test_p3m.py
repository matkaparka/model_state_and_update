"""Pause3 MLP 先导的单测：手算阳性对照（分叉、交换、保持、重载）与实现自检。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3m_accept as P  # noqa: E402
import p3m_control as H  # noqa: E402
import p3m_core as C  # noqa: E402
import p3m_e1 as E  # noqa: E402

TABLE = {'甲': (0.095459, -0.007813), '乙': (-0.007813, 0.095459)}   # 设计表按六位小数四舍五入（-1/128 记为 -0.007813）
TOL = 6e-7


# ---- 手算阳性对照 ------------------------------------------------------------------------------------------------
def test_control_fork_table():
    mu = []
    for name, (u, v) in H.STATES.items():
        assert H.predict(u, v, H.X_TASK[0]) == 0 and H.predict(u, v, H.X_TASK[1]) == 0
        g = [H.gain(u, v, a) for a in (0, 1, 2)]
        assert g[0] == pytest.approx(TABLE[name][0], abs=TOL)
        assert g[1] == pytest.approx(TABLE[name][1], abs=TOL)
        assert g[2] == 0.0
        mu.append(g)
    mu = np.array(mu)
    assert mu[0, 1] == mu[1, 0] == -1 / 128
    assert mu.mean(0).max() == pytest.approx(0.043823, abs=TOL)          # 最佳固定动作
    assert mu.max(1).mean() == pytest.approx(0.095459, abs=TOL)          # 按真实状态选
    assert E.headroom(mu) == pytest.approx(0.051636, abs=1e-6)            # 余量
    assert [E.argmax_tie(m) for m in mu] == [C.A, C.B]


def test_control_swap_and_output_readout():
    R = {n: H.hidden_readout(u, v) for n, (u, v) in H.STATES.items()}
    assert not np.allclose(R['甲'], R['乙'])
    for n, (u, v) in H.STATES.items():
        assert np.all(H.output_readout(u, v) == 0)                        # 输出层读数始终为零

    def selector(r):        # 依赖隐藏读数的最优选择器：读数与哪个状态一致，就选那个状态的最优动作
        return 0 if np.allclose(r, R['甲']) else 1
    best = {'甲': 0, '乙': 1}
    for n, (u, v) in H.STATES.items():
        assert selector(R[n]) == best[n]
    swapped = {'甲': R['乙'], '乙': R['甲']}
    for n, (u, v) in H.STATES.items():
        a = selector(swapped[n])                                          # 动作仍在原状态执行
        assert a != best[n]
        assert H.gain(u, v, a) == -1 / 128                                   # 精确值 -0.0078125


def test_control_keep_and_reload():
    for n, (u, v) in H.STATES.items():
        u2, v2 = H.write(u, v, 2)
        assert np.array_equal(u2, u) and np.array_equal(v2, v)
        ua, va = H.write(u, v, 0)
        ur, vr = H.from_bytes(H.to_bytes(ua, va))                          # 保存、清空、重载
        assert np.array_equal(ur, ua) and np.array_equal(vr, va)
        for x in H.X_TASK:
            assert H.predict(ur, vr, x) == H.predict(ua, va, x)
        n1 = H.write(ua, va, 1)
        n2 = H.write(ur, vr, 1)                                           # 下一次更新逐位相同
        assert H.to_bytes(*n1) == H.to_bytes(*n2)


# ---- 实现自检 ----------------------------------------------------------------------------------------------------
def test_gradient_matches_finite_differences():
    fam = C.make_family(C.SPLIT['unit'], 0)
    X, y = C.stream_batch(fam, C.PREFIX, 1, C.A)
    th = fam.theta0.copy()

    def loss(t, task):
        _, z = C.forward(t, X[:16])
        p = C.expit(z[:, task])
        yy = y[:16] if task == C.A else (X[:16] @ fam.w[C.B] > 0).astype(float)
        return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    for task in (C.A, C.B):
        yy = y[:16] if task == C.A else (X[:16] @ fam.w[C.B] > 0).astype(float)
        g = C.grad(th, X[:16], yy, task)
        num = np.zeros_like(th)
        for i in range(len(th)):
            e = np.zeros_like(th)
            e[i] = 1e-6
            num[i] = (loss(th + e, task) - loss(th - e, task)) / 2e-6
        assert np.allclose(g, num, atol=1e-7)
        other = slice(C.HID * C.D_IN + C.HID + (1 - task) * C.HID, C.HID * C.D_IN + C.HID + (2 - task) * C.HID)
        assert np.all(g[other] == 0)


def test_family_design_balanced():
    fams = [C.make_family(C.SPLIT['dev'], f) for f in range(16)]
    combos = [(f.p, f.start_pos, f.forced7) for f in fams]
    assert len(set(combos[:8])) == 8 and len(set(combos[8:])) == 8
    for f in fams:
        assert 0.25 <= f.cos <= 0.75
        assert abs(float(f.w[0] @ f.w[1]) - f.cos) < 1e-12
        assert np.allclose(np.linalg.norm(f.w, axis=1), 1)
        assert [f.pos_frac(t) for t in (1, 6, 7, 12, 13, 19, 24)] == \
            [f.start_pos, f.start_pos, 1 - f.start_pos, 1 - f.start_pos, f.start_pos, 1 - f.start_pos,
             1 - f.start_pos]


def test_write_variants():
    fam = C.make_family(C.SPLIT['unit'], 1)
    X, y = C.stream_batch(fam, C.PREFIX, 3, C.B)
    a = C.write(fam.theta0, C.B, X, y, 0.05, 0)
    b = C.write(fam.theta0, C.B, X, y, 0.05, 1)
    assert not np.array_equal(a, b)                                       # 两种小批顺序给出不同状态
    assert np.linalg.norm(a - b) < 1e-2
    s1 = fam.theta0 - 0.05 * C.grad(fam.theta0, X[:16], y[:16], C.B)
    assert np.array_equal(C.write(fam.theta0, C.B, X, y, 0.05, 0, 'one'), s1)
    head_a = slice(C.HID * C.D_IN + C.HID, C.HID * C.D_IN + 2 * C.HID)
    assert np.array_equal(a[head_a], fam.theta0[head_a])                  # 写 B 不动任务 A 的头


def test_twins_share_public_history_and_futures():
    fam = C.make_family(C.SPLIT['unit'], 2)
    th_w, th6, twins, digests = E.build_twins(fam, 0.05, 'order')
    assert digests[0] == digests[1]
    assert not np.array_equal(twins[0], twins[1])
    acts = {t: (C.A if t % 2 else C.B) for t in range(1, 8)}
    acts[7] = fam.forced7
    other = dict(acts)
    other[3] = C.K
    assert C.public_history_digest(fam, 8, other, {}, {}) != C.public_history_digest(fam, 8, acts, {}, {})
    p0 = C.make_panels(fam, 1000, th_w)
    p0b = C.make_panels(fam, 1000, th_w)
    p1 = C.make_panels(fam, 1001, th_w)
    assert E.future_digest(fam, 0, p0) == E.future_digest(fam, 0, p0b)
    assert E.future_digest(fam, 0, p0) != E.future_digest(fam, 1, p1)


def test_reload_and_damage_bookkeeping():
    fam = C.make_family(C.SPLIT['unit'], 3)
    th_w = C.warmup(fam, 0.05)
    pan = C.make_panels(fam, 1000, th_w)
    ev = C.evaluate(th_w, pan)
    assert ev['d_A'] == 0 and ev['d_B'] == 0 and ev['d_A_den'] == int(pan.d_den_mask[0].sum())
    X, y = C.stream_batch(fam, 1000, 9, C.A)
    th = C.write(th_w, C.A, X, y, 0.05, 1)
    re = C.from_bytes(C.to_bytes(th))
    assert C.to_bytes(re) == C.to_bytes(th)
    X2, y2 = C.stream_batch(fam, 1000, 10, C.B)
    assert C.to_bytes(C.write(re, C.B, X2, y2, 0.05, 0)) == C.to_bytes(C.write(th, C.B, X2, y2, 0.05, 0))
    assert C.evaluate(re, pan) == C.evaluate(th, pan)
    J = C.utility(ev, fam.p, 3, 0.001)
    assert J == pytest.approx(fam.p * ev['q_A'] + (1 - fam.p) * ev['q_B'] - 0.003)


def test_readout_shape_and_order_statistics():
    fam = C.make_family(C.SPLIT['unit'], 4)
    r = C.readout(fam.theta0, fam.anchors)
    ri = C.readout(fam.theta0, fam.anchors, keep_identity=True)
    assert r.shape == (48,) and ri.shape == (48,)
    for i in range(3):
        assert np.all(np.diff(r[16 * i:16 * (i + 1)]) >= 0)
        assert np.allclose(np.sort(ri[16 * i:16 * (i + 1)]), r[16 * i:16 * (i + 1)])


def test_e1_family_runs_and_analysis_on_tiny_case():
    r = E.run_family((C.SPLIT['unit'], 5, 4, 0.05, 'order', False))
    assert len(r['rows']) == 2 * 3 * 4
    by = {}
    for row in r['rows']:
        by.setdefault((row['k'], row['s']), {})[row['a']] = row
    for (k, s), d in by.items():
        assert d[C.K]['n_writes'] + 1 == d[C.A]['n_writes'] == d[C.B]['n_writes']
    res = E.analyze([r], 0.001, n_boot=200)
    fam = res['families'][0]
    assert fam['upper'] >= fam['plug_in'] - 1e-12
    assert fam['crossfit_lower'] <= fam['crossfit_selectable'] + 1e-12


def test_policies():
    fam = C.make_family(C.SPLIT['dev'], 0)
    seq = ''.join(C.NAMES[P.pol_prio(t, fam, {}, {})] for t in range(1, 25))
    assert abs(seq.count('A') - round(24 * fam.p)) <= 1
    assert P.pol_weaker(2, fam, {}, {}) == C.B
    fbs = {1: np.array([0.5, 0.5, 0.9, 0.6])}
    assert P.pol_weaker(4, fam, {}, fbs) == (C.A if fam.p * 0.1 >= (1 - fam.p) * 0.4 else C.B)
