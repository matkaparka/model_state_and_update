"""E1 停止判据盲测的单测（PLAN.md 第 9 节）。只用 CPU。"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
sys.path.insert(0, str(HERE))
import bt_decide as D  # noqa: E402
import bt_pop as P  # noqa: E402
import bt_run as RUN  # noqa: E402
import bt_score as S  # noqa: E402

sys.path.insert(0, str(P3 / 'mlp'))
import p3m_control as HC  # noqa: E402
import p3m_e1 as M  # noqa: E402
import cap_analysis as CA  # noqa: E402


# ---- 适配器复现原分析 ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('run', ['e1_dev', 'e1_confirm'])
def test_mlp_adapter_reproduces_original(run):
    fams, _ = M.load(P3 / 'mlp' / 'runs' / run)
    d = D.decide_mlp(M.g_array(fams, 0.001))
    a = json.loads((P3 / 'mlp' / 'runs' / run / 'analysis.json').read_text(encoding='utf-8'))
    s = a['summary']['0.001']
    assert d['UB'] == s['UB'] and d['LB'] == s['LB']
    assert d['confirmed'] == s['reversal_confirmed_halves'] and d['found'] == s['reversal_found_halves']
    assert d['upper_mean'] == s['upper_mean'] and d['lower_mean'] == s['crossfit_lower_mean']
    assert a['verdict'].startswith(d['verdict'] + ':') and d['verdict'] == 'STOP'


def test_qwen_adapter_reproduces_original():
    recs = CA.load(P3 / 'capacity' / 'runs' / 'cap_dev1')
    G = np.array([CA.prefix_stats(recs[n], 0.001)['G'] for n in sorted(recs)])
    d = D.decide_qwen(G)
    e = json.loads((P3 / 'capacity' / 'runs' / 'cap_dev1' / 'analysis.json').read_text(encoding='utf-8'))['e1']['0.001']
    for k in ('LB', 'LB_lower95', 'UB', 'UB_upper95', 'M_hat', 'verdict'):
        assert d[k] == e[k], k
    assert d['verified'] == e['verified_reversals'] and d['unsettled'] == e['unsettled']
    assert d['decision'] == 'STOP'


# ---- 真值的构造 ------------------------------------------------------------------------------------------------------
def test_handcalc_control_margin_and_symmetric_table():
    mu = np.array([[HC.gain(u, v, a) for a in (0, 1, 2)] for u, v in HC.STATES.values()])   # 动作顺序 A、B、K
    assert P.margin(mu) == pytest.approx(M.headroom(mu), abs=1e-15)
    assert round(P.margin(mu), 6) == 0.051636
    beta, c = P.donor_tables(mu[None, ..., None])                            # 一个供体、一份未来
    rebuilt, tau = P.reversed_table(beta[0], c[0], P.margin(mu), P.SCALES['mlp']['idx'], 'sym')
    assert np.allclose(rebuilt, mu, atol=1e-15) and tau == pytest.approx(2 * P.margin(mu))


@pytest.fixture(scope='module')
def sources():
    return {s: P.source_G(s) for s in P.SCALES}


def test_populations_hit_targets_exactly(sources):
    conds = P.conditions()
    assert len(conds) == 86 and len({P.cond_key(c) for c in conds}) == 86
    for c in conds:
        pop = P.population(c, sources[c['scale']])
        assert abs(pop['mean_margin'] - c['target']) < 1e-12
        assert np.abs(pop['margins'][:, 0]).max() < 1e-15                  # 零收益底表
        assert np.abs(pop['bounds'][:, 0]).max() < 1e-15
        assert pop['weights'].sum() == pytest.approx(1.0, abs=1e-15)
        if c['f'] > 0:
            assert np.allclose(pop['margins'][:, 1], c['target'] / c['f'], atol=1e-12, rtol=0)
            if c['scale'] == 'mlp':
                assert np.allclose(pop['bounds'][:, 1], pop['margins'][:, 1], atol=1e-12, rtol=0)
            elif c['design'] == 'sym':                                      # 限容量上界恰等于余量
                assert np.allclose(pop['bounds'][:, 1], pop['margins'][:, 1], atol=1e-12, rtol=0)
            else:
                assert np.all(pop['bounds'][:, 1] >= pop['margins'][:, 1] - 1e-12)
            idx = P.SCALES[c['scale']]['idx']
            assert all(np.argmax(t[0]) == idx['A'] and np.argmax(t[1]) == idx['B'] for t in pop['tables'][:, 1])


def test_residual_pool(sources):
    for s, G in sources.items():
        H, F = G.shape[0], G.shape[-1]
        pool = P.residual_pool(G)
        assert pool.shape == (H * F, 2, 3)
        k = np.sqrt(F / (F - 1))
        per = pool.reshape(H, F, 2, 3)
        assert np.abs(per.mean(axis=1)).max() < 1e-15
        assert np.allclose(per[3, 2] / k, G[3, :, :, 2] - G[3].mean(axis=-1), atol=1e-15)


def test_draw_reproducible_and_shaped(sources):
    for s, G in sources.items():
        pool = P.residual_pool(G)
        pop = P.population(dict(scale=s, design='sym', f=0.1, target=0.012), G)
        G1, rev1, m1 = P.draw(pop, pool, 7)
        G2, rev2, m2 = P.draw(pop, pool, 7)
        G3, _, _ = P.draw(pop, pool, 8)
        sc = P.SCALES[s]
        assert G1.shape == (sc['n_prefix'], 2, 3, sc['n_fut']) and G1.flags['C_CONTIGUOUS']
        assert D.sample_sha(G1) == D.sample_sha(G2) != D.sample_sha(G3)
        assert np.array_equal(rev1, rev2) and m1 == m2
        assert m1 == pytest.approx(rev1.mean() * 0.12, abs=1e-12)
        null = P.population(dict(scale=s, design='null', f=0.0, target=0.0), G)
        assert P.draw(null, pool, 0)[1].sum() == 0


# ---- 盲法 -------------------------------------------------------------------------------------------------------------
def imports(path: Path) -> tuple[set, set]:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    top, nested = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {a.name for a in node.names} if isinstance(node, ast.Import) else {node.module}
            (top if node in tree.body else nested).update(names)
    return top, nested


def test_analysis_side_never_imports_population_module():
    top, nested = imports(HERE / 'bt_decide.py')
    assert 'bt_pop' not in top | nested
    top, nested = imports(HERE / 'bt_run.py')
    assert 'bt_pop' not in top and 'bt_pop' in nested                     # 只在主进程的 run() 里导入
    code = 'import sys; sys.path.insert(0, r"%s"); import bt_decide; print("bt_pop" in sys.modules)' % HERE
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == 'False'


def test_wilson():
    assert S.wilson(0, 10)[0] == 0.0 and S.wilson(0, 10)[1] == pytest.approx(0.27753, abs=1e-5)
    assert S.wilson(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert S.wilson(2000, 2000)[1] == 1.0 and S.wilson(2000, 2000)[0] == pytest.approx(0.998083, abs=1e-6)


def test_pipeline_smoke(tmp_path):
    """另一套种子、每条件 3 轮：抽样、分析、评分整条流程能跑通，散列与盲法标记核对通过（不看指标）。"""
    out = tmp_path / 'smoke'
    info = RUN.run(out, reps=3, workers=2, smoke=True, plan_sha=None)
    assert info['records'] == 86 * 3 and info['all_workers_blind']
    S.main([str(out)])
    res = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    ch = res['checks']
    assert ch['verdicts'] == ch['expected'] == 258
    assert ch['missing'] == ch['duplicates'] == ch['sha_mismatch'] == 0 and ch['all_workers_blind'] and ch['smoke']
    for name in ('fig_stop_sym.png', 'fig_stop_main.png', 'fig_cover_sym.png', 'tables.md'):
        assert (out / name).stat().st_size > 0


# ---- PLAN_32.md 的补充规模 ------------------------------------------------------------------------------------------------
RUN1 = HERE / 'runs' / 'blind_001'


@pytest.mark.skipif(not (RUN1 / 'truth_reps.json.gz').exists(), reason='blind_001 not present')
def test_v1_conditions_and_samples_still_reproduce(sources):
    truth = S.read_gz_json(RUN1 / 'truth.json.gz')
    reps = S.read_gz_json(RUN1 / 'truth_reps.json.gz')
    assert sorted(P.cond_key(c) for c in P.conditions()) == sorted(c['key'] for c in truth['conditions'])
    picks = [c for c in truth['conditions'] if c['key'] in ('bt1|qwen|sym|0.1|0.012', 'bt1|mlp|main|0.3|0.0075',
                                                             'bt1|qwen|null|0|0', 'bt1|mlp|sym|0.8|0.02')]
    assert len(picks) == 4
    for c in picks:
        pop = P.population(dict(scale=c['scale'], design=c['design'], f=c['f'], target=c['target']), sources[c['scale']])
        assert pop['seed'] == c['seed'] and pop['mean_margin'] == c['mean_margin']
        pool = P.residual_pool(sources[c['scale']])
        for rep, sha, n_rev, _ in (reps[c['code']][0], reps[c['code']][-1]):
            G, rev, _ = P.draw(pop, pool, rep)
            assert D.sample_sha(G) == sha and int(rev.sum()) == n_rev


def test_qwen32_scale(sources):
    conds = P.conditions(('qwen32',))
    assert len(conds) == 43 and all(c['scale'] == 'qwen32' for c in conds)
    a = P.population(dict(scale='qwen', design='sym', f=0.1, target=0.012), sources['qwen'])
    b = P.population(dict(scale='qwen32', design='sym', f=0.1, target=0.012), sources['qwen32'])
    assert np.array_equal(a['tables'], b['tables']) and a['seed'] != b['seed']
    G, _, _ = P.draw(b, P.residual_pool(sources['qwen32']), 0)
    assert G.shape == (32, 2, 3, 4) and D.DECIDE[G.shape] is D.decide_qwen
    d = D.decide_qwen(G)
    assert d['verdict'] in ('STOP', 'GO_E2', 'UNDECIDED')
