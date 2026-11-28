"""CPU tests for A1 (mlp/addon/PLAN_A1.md §8).

  python -m pytest -q test_a1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import a1_e2 as E2  # noqa: E402
import a1_env as E  # noqa: E402
import a1_run as R  # noqa: E402
import p3m_core as C  # noqa: E402
import p3m_e1 as P1  # noqa: E402


def test_width8_learner_matches_core():
    g = np.random.default_rng(0)
    th = C.init_params(g)
    X = g.standard_normal((32, C.D_IN))
    y = (g.random(32) < 0.5).astype(float)
    for task in (C.A, C.B):
        assert np.array_equal(E.grad(th, X, y, task, 8), C.grad(th, X, y, task))
        assert np.array_equal(E.forward(th, X, 8)[1], C.forward(th, X)[1])
        fam = E.make_fam(12, 0, E.Learner('S1', 8))
        for bit in (0, 1):
            assert np.array_equal(E.write(fam, th, task, X, y, bit=bit), C.write(th, task, X, y, 0.1, bit))


def test_s1_reproduces_original_e1_rows():
    new = E.run_family((12, 0, 2, 'S1', 8))
    old = P1.run_family((12, 0, 2, 0.1, 'order', False))
    rows_new = new['rows']['16']
    assert len(rows_new) == len(old['rows'])
    for a, b in zip(rows_new, old['rows']):
        assert (a['k'], a['s'], a['a']) == (b['k'], b['s'], b['a'])
        assert a['G'] == b['G'] and a['q_A'] == b['q_A'] and a['d_B'] == b['d_B']
    assert new['public_history_sha'] and new['twin_param_l2'] == pytest.approx(old['twin_param_l2'])


@pytest.mark.parametrize('source,width', [('S1', 8), ('S2', 8), ('S3', 4), ('S3', 8), ('NL', 8)])
def test_twins_share_public_history(source, width):
    fam = E.make_fam(32, 3, E.Learner(source, width))
    tw = E.build_twins(fam)
    assert tw['digests'][0] == tw['digests'][1]
    acts = E.prefix_actions(fam)
    acts[3] = C.K
    assert E.public_digest(fam, acts) != tw['digests'][0]
    assert not np.array_equal(tw['states'][0], tw['states'][1])
    same_init = np.array_equal(E.init_theta(fam, 0), E.init_theta(fam, 1))
    assert same_init == (source in ('S1', 'S2'))
    if source == 'S1':
        assert np.array_equal(tw['warms'][0], tw['warms'][1])


def test_s2_writes_use_half_batches():
    fam = E.make_fam(32, 1, E.Learner('S2', 8))
    sub0, sub1 = E.subset_bits(fam, C.PREFIX, 3, 0), E.subset_bits(fam, C.PREFIX, 3, 1)
    assert len(sub0) == C.MB and len(set(sub0.tolist())) == C.MB and not np.array_equal(sub0, sub1)
    th = E.init_theta(fam, 0)
    X, y = E.stream_batch(fam, C.PREFIX, 3, C.A)
    one = E.write(fam, th, C.A, X, y, subset=sub0)
    assert np.array_equal(one, th - 0.1 * E.grad(th, X[sub0], y[sub0], C.A, 8))


def test_decision_write_has_six_steps():
    fam = E.make_fam(32, 2, E.Learner('S3', 4))
    th = E.init_theta(fam, 0)
    X, y = E.stream_batch(fam, C.PREFIX, 8, C.B)
    w6 = E.future_write(fam, th, C.B, X, y, 1000, 8, decision=True)
    bit = C.order_bit(fam.base, 1000, 8)
    first, second = ((X[:16], y[:16]), (X[16:], y[16:])) if bit == 0 else ((X[16:], y[16:]), (X[:16], y[:16]))
    assert np.array_equal(w6, E.sgd(th, C.B, [first, second] * 3, 0.1, 4))
    w2 = E.future_write(fam, th, C.B, X, y, 1000, 9)
    assert np.array_equal(w2, E.sgd(th, C.B, [(X[:16], y[:16]), (X[16:], y[16:])] if C.order_bit(fam.base, 1000, 9) == 0
                                    else [(X[16:], y[16:]), (X[:16], y[:16])], 0.1, 4))


def test_nl_labels_are_xor_type():
    fam = E.make_fam(32, 5, E.Learner('NL', 8))
    XA, yA = E.stream_batch(fam, C.PREFIX, 1, C.A)
    XB, yB = E.stream_batch(fam, C.PREFIX, 1, C.B)
    u1, u2 = XA @ fam.nl_basis[0], XA @ fam.nl_basis[1]
    assert np.array_equal(yA, (u1 * u2 > 0).astype(float))
    v1, v2 = XB @ fam.nl_basis[0], XB @ fam.nl_basis[1]
    assert np.array_equal(yB, (abs(v1) > abs(v2)).astype(float))
    assert abs(fam.nl_basis[0] @ fam.nl_basis[1]) < 1e-12


def test_family_run_structure():
    r = E.run_family((32, 4, 3, 'S3', 8))
    assert set(r['rows']) == {str(L) for L in E.LS} and len(r['future_sha']) == 3
    imm = np.array(r['immediate'])
    assert np.all(imm[:, C.K, :] == 0)                              # keep has no immediate change
    assert len(r['readout'][0]) == 48 and len(r['readout_out'][0]) == 32 and len(r['public']) == 9
    for L in E.LS:
        rows = r['rows'][str(L)]
        assert len(rows) == 3 * 2 * 3 and all(x['n_writes'] == 7 + (x['a'] != C.K) + L for x in rows)
    # the same future gives the same panels and continuation data in both states (only the masks differ)
    fam = E.make_fam(32, 4, E.Learner('S3', 8))
    tw = E.build_twins(fam)
    p0, p1 = (E.make_panels(fam, 1000, tw['warms'][s]) for s in (0, 1))
    assert E.future_digest(fam, 0, p0) == E.future_digest(fam, 0, p1)


def fake_family(fid, rule_sign, rng):
    """A family whose better write depends on the sign of readout[0]: twins get opposite signs."""
    out = dict(fid=fid, p=0.5, public=[0.5] * 9, readout=[], readout_out=[], immediate=[], end={}, rows={})
    end = []
    for s in (0, 1):
        r0 = rule_sign * (1 if s == 0 else -1) * (1 + rng.random())
        out['readout'].append([r0] + rng.normal(0, 0.1, 47).tolist())
        out['readout_out'].append(rng.normal(0, 0.1, 32).tolist())
        good = C.A if r0 > 0 else C.B
        imm = np.zeros((3, 2))
        imm[good] = [0.05 * abs(r0), 0.05 * abs(r0)]
        imm[1 - good] = [-0.02, -0.02]
        out['immediate'].append(imm.tolist())
        e = np.full((3, 4), 0.5)
        e[:, 2:] = 0.0
        e[:, :2] += imm.sum(1, keepdims=True) / 2
        end.append(e.tolist())
    out['end']['4'] = end
    rows = []
    for k in range(2):
        for s in (0, 1):
            for a in C.ACTIONS:
                q = end[s][a][0]
                rows.append(dict(fid=fid, k=k, s=s, a=a, G={'0.001': q - 0.001 * (7 + (a != C.K) + 4)}, d_A=0.0,
                                 d_B=0.0))
    out['rows']['4'] = rows
    return out


def test_selector_reads_state_and_swap_fails():
    rng = np.random.default_rng(1)
    dev = [fake_family(i, 1 if i % 2 else -1, rng) for i in range(64)]
    conf = [fake_family(1000 + i, 1 if i % 2 else -1, rng) for i in range(32)]
    res = E2.run_e2(dev, conf, 4, m_hat=0.01, cost_units=0.1)
    m = res['means']
    assert m['real'] > m['public'] + 0.01 and m['real'] > m['swapped'] + 0.01
    assert res['choice_changed_by_swap'] > 0.9
    assert res['diffs']['real_minus_swapped']['t95'][0] > 0 and res['e2_holds']


def test_selection_rules():
    def cell(lb, rev, m=0.02):
        return dict(LB=lb, reversal_rate=rev, plug_in_mean=m)
    cells = {('S3', 8, 0): cell(0.02, 0.5), ('S3', 8, 2): cell(0.015, 0.5), ('S3', 4, 4): cell(0.012, 0.4),
             ('S3', 4, 16): cell(0.001, 0.9)}
    assert R.select_cell(cells)['L'] == 2                          # equal reversal rate: non-zero L wins
    cells[('S3', 4, 4)] = cell(0.012, 0.6)
    assert (R.select_cell(cells)['width'], R.select_cell(cells)['L']) == (4, 4)
    assert R.select_cell({('S3', 8, 0): cell(0.009, 0.9)}) is None
    assert R.nl_triggered({('S3', 8, 0): cell(0.0, 0.2, 0.004)}) and R.nl_triggered({})
    assert not R.nl_triggered({('S3', 8, 0): cell(0.0, 0.2, 0.011)})
    assert R.fallback_source({('S3', 4, 0): cell(0, 0, 0.009), ('S3', 8, 2): cell(0, 0, 0.012)}, 'S3') == 8


def test_cell_stats_on_original_format():
    fams = [E.run_family((32, f, 4, 'S1', 8)) for f in range(4)]
    s = R.cell_stats(fams, 16)
    assert s['n_families'] == 4 and s['n_futures'] == 4 and s['verdict'] in ('PASS', 'STOP', 'UNDECIDED')
    assert s['plug_in_boot95'][0] <= s['plug_in_mean'] <= s['plug_in_boot95'][1]


def test_pipeline_end_to_end_small(tmp_path, monkeypatch):
    """The whole frozen pipeline on unit-test splits (codes 91-95), few families and futures; L* forced."""
    monkeypatch.setattr(E, 'SPLIT', dict(accept=91, dev=92, confirm=93, e2dev=94, nl_accept=95))
    for name, value in (('N_DEV', 4), ('F_DEV', 2), ('N_CONF', 4), ('F_CONF', 2), ('N_E2DEV', 8), ('F_E2DEV', 2),
                        ('WORKERS', 2)):
        monkeypatch.setattr(R, name, value)
    monkeypatch.setattr(R, 'check_freeze', lambda: 'test')
    monkeypatch.setattr(R, 'select_cell', lambda cells: dict(source='S3', width=8, L=4, LB=0.02, reversal_rate=0.5,
                                                             plug_in=0.02) if cells else None)
    out = tmp_path / 'a1'
    R.pipeline(out)
    res = R.analyze(out)
    assert set(res['dev']) == {'S1-W8', 'S2-W8', 'S3-W4', 'S3-W8'} or 'FAIL' in str(res)
    assert set(res['confirm']) == {'S1-W8', 'S3-W8'} and (out / 'e2.json').exists()
    assert 'judgment' in res and set(res['e2']['means']) == set(E2.ARMS)


def test_fallback_uses_s3_when_nl_was_not_scanned(tmp_path, monkeypatch):
    """§5 without L*: NL triggered but failing acceptance leaves no NL cells, so the S3 width is confirmed."""
    monkeypatch.setattr(E, 'SPLIT', dict(accept=91, dev=92, confirm=93, e2dev=94, nl_accept=95))
    for name, value in (('N_DEV', 4), ('F_DEV', 2), ('N_CONF', 4), ('F_CONF', 2), ('WORKERS', 2)):
        monkeypatch.setattr(R, name, value)
    monkeypatch.setattr(R, 'check_freeze', lambda: 'test')
    monkeypatch.setattr(R, 'select_cell', lambda cells: None)
    monkeypatch.setattr(R, 'nl_triggered', lambda cells: True)
    real_accept = R.run_accept
    monkeypatch.setattr(R, 'run_accept', lambda out, src, w, split: (
        dict(criteria=dict(passed=False)) if src == 'NL' else real_accept(out, src, w, split)))
    out = tmp_path / 'a1'
    R.pipeline(out)
    import json
    sel = json.loads((out / 'selection.json').read_text())
    assert sel['nl_run'] and sel['confirm_source'][0] == 'S3' and not (out / 'e2.json').exists()
