"""E1 停止判据盲测：残差池、已知真值的总体与每轮抽样（PLAN.md 第 2–4 节），只用 CPU。

真值只出现在本模块和 bt_run.py 的主进程里；分析进程只用 bt_decide.py，不导入本模块。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
for sub in ('mlp', 'capacity'):
    if str(P3 / sub) not in sys.path:
        sys.path.insert(0, str(P3 / sub))

WEIGHT = 0.001                      # 两项原分析的主成本权重（MLP 的 λ，限容量的 C_action 权重）
DELTA = 0.01
FREQS = (0.8, 0.3, 0.1)             # 多数小幅、中间档、少数大幅
TARGETS = (0.0025, 0.005, 0.0075, 0.010, 0.012, 0.015, 0.020)
DESIGNS = ('sym', 'main')           # 主设计：对称反转；次设计：保留 A、B 主效应
N_REP = 2000

SCALES = {
    'mlp': dict(n_prefix=64, n_fut=16, idx=dict(A=0, B=1, K=2), src='mlp/runs/e1_dev'),
    'qwen': dict(n_prefix=8, n_fut=4, idx=dict(K=0, A=1, B=2), src='capacity/runs/cap_dev1'),
    # PLAN_32.md：总体、残差与 qwen 完全相同，只把每轮前缀数改为 32
    'qwen32': dict(n_prefix=32, n_fut=4, idx=dict(K=0, A=1, B=2), src='capacity/runs/cap_dev1'),
}
DEFAULT_SCALES = ('mlp', 'qwen')    # v1（PLAN.md）的条件列表


# ---- 来源与残差池 ------------------------------------------------------------------------------------------------
def source_G(scale: str) -> np.ndarray:
    """原分析所用的分支得分，形状 (H, 2, 3, F)，动作顺序沿用各自的代码。"""
    if scale == 'mlp':
        import p3m_e1 as M
        fams, _ = M.load(P3 / SCALES['mlp']['src'])
        return M.g_array(fams, WEIGHT)
    import cap_analysis as CA
    recs = CA.load(P3 / SCALES['qwen']['src'])
    return np.array([CA.prefix_stats(recs[n], WEIGHT)['G'] for n in sorted(recs)])


def residual_pool(G: np.ndarray) -> np.ndarray:
    """每个（前缀，状态，动作）内中心化；每个（前缀，未来）给一个 2×3 向量，乘 √(F/(F−1))。形状 (H·F, 2, 3)。"""
    F = G.shape[-1]
    R = G - G.mean(axis=-1, keepdims=True)
    return np.ascontiguousarray(R.transpose(0, 3, 1, 2).reshape(-1, 2, 3)) * np.sqrt(F / (F - 1))


def donor_tables(G: np.ndarray):
    """β_h(a)：两状态平均后的动作得分；c_h(s)：状态的整体平移。"""
    mu = G.mean(axis=-1)                                     # (H, 2, 3)
    beta = mu.mean(axis=1)                                   # (H, 3)
    c = mu.mean(axis=2) - mu.mean(axis=(1, 2))[:, None]      # (H, 2)
    return beta, c


# ---- 余量与无噪声上界 ----------------------------------------------------------------------------------------------
def margin(mu) -> float:
    """M = [max_a μ(0,a) + max_a μ(1,a)]/2 − max_a [μ(0,a)+μ(1,a)]/2。"""
    mu = np.asarray(mu, float)
    return float((mu[0].max() + mu[1].max()) / 2 - mu.mean(axis=0).max())


def true_bound(scale: str, mu) -> float:
    """原上界在无噪声时的值：限容量为 (max d − min d)/4；MLP 的家族上限取区间宽度为零。"""
    mu = np.asarray(mu, float)
    idx = SCALES[scale]['idx']
    if scale.startswith('qwen'):
        d = mu[0] - mu[1]
        return float((d.max() - d.min()) / 4)
    A, B, K = idx['A'], idx['B'], idx['K']
    D = mu - mu[:, [K]]
    return float(np.mean([max(0.0, D[s, A], D[s, B]) for s in (0, 1)])
                 - max(0.0, D[:, A].mean(), D[:, B].mean()))


def pattern(idx: dict) -> np.ndarray:
    z = np.zeros((2, 3))
    z[0, idx['A']], z[0, idx['B']], z[1, idx['A']], z[1, idx['B']] = 0.5, -0.5, -0.5, 0.5
    return z


def solve_tau(b: np.ndarray, m: float, idx: dict) -> float:
    """二分求 τ ≥ 0，使 margin(b + τ·z) = m（余量对 τ 连续、不减）。"""
    z = pattern(idx)
    f = lambda t: margin(b[None, :] + t * z) - m          # noqa: E731
    lo, hi = 0.0, 2.0 * (m + float(b.max() - b.min())) + 1e-12
    if f(hi) < 0:
        raise ValueError('bracket failed')
    for _ in range(400):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if f(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


def reversed_table(beta_h, c_h, m: float, idx: dict, design: str):
    b = np.array(beta_h, float)
    A, B, K = idx['A'], idx['B'], idx['K']
    if design == 'sym':
        abar = (b[A] + b[B]) / 2
        b[A] = b[B] = abar
        tau = 2.0 * (m + max(0.0, b[K] - abar))
    elif design == 'main':
        tau = solve_tau(b, m, idx)
    else:
        raise ValueError(design)
    mu = b[None, :] + tau * pattern(idx) + np.asarray(c_h, float)[:, None]
    return mu, float(tau)


# ---- 条件与总体 ----------------------------------------------------------------------------------------------------
def cond_key(c: dict) -> str:
    return f"bt1|{c['scale']}|{c['design']}|{c['f']:g}|{c['target']:g}"


def conditions(scales=DEFAULT_SCALES) -> list[dict]:
    out = []
    for scale in scales:
        out.append(dict(scale=scale, design='null', f=0.0, target=0.0))
        for design in DESIGNS:
            for f in FREQS:
                for t in TARGETS:
                    out.append(dict(scale=scale, design=design, f=f, target=t))
    return out


def cond_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')


def population(c: dict, G: np.ndarray) -> dict:
    """类型 =（供体，是否反转）。tables 形状 (H, 2, 2, 3)：第二维 0 为零收益底表，1 为反转表。"""
    scale, f, target = c['scale'], float(c['f']), float(c['target'])
    idx = SCALES[scale]['idx']
    beta, cs = donor_tables(G)
    H = len(beta)
    null = beta[:, None, :] + cs[:, :, None]
    if f == 0.0:
        m, rev, taus = 0.0, null.copy(), [0.0] * H
    else:
        m = target / f
        pairs = [reversed_table(beta[h], cs[h], m, idx, c['design']) for h in range(H)]
        rev, taus = np.array([p[0] for p in pairs]), [p[1] for p in pairs]
    tables = np.stack([null, rev], axis=1)
    weights = np.stack([np.full(H, (1 - f) / H), np.full(H, f / H)], axis=1)
    margins = np.array([[margin(tables[h, k]) for k in (0, 1)] for h in range(H)])
    bounds = np.array([[true_bound(scale, tables[h, k]) for k in (0, 1)] for h in range(H)])
    return dict(**c, key=cond_key(c), seed=cond_seed(cond_key(c)), m=m, tables=tables, weights=weights,
                margins=margins, bounds=bounds, taus=taus,
                mean_margin=float((weights * margins).sum()), mean_bound=float((weights * bounds).sum()))


def draw(pop: dict, pool: np.ndarray, rep: int):
    """第 rep 轮：依次抽供体、是否反转、残差编号。返回分支得分 (n, 2, 3, F)、反转标记和样本平均余量。"""
    sc = SCALES[pop['scale']]
    n, F = sc['n_prefix'], sc['n_fut']
    rng = np.random.default_rng([pop['seed'], rep])
    H = pop['tables'].shape[0]
    donor = rng.integers(0, H, n)
    rev = (rng.random(n) < pop['f']).astype(np.int64)
    ridx = rng.integers(0, len(pool), (n, F))
    mu = pop['tables'][donor, rev]                                       # (n, 2, 3)
    G = np.ascontiguousarray(mu[..., None] + pool[ridx].transpose(0, 2, 3, 1), dtype=np.float64)
    m_sample = float(pop['margins'][donor, rev].mean())
    return G, rev, m_sample
