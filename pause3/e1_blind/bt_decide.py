"""E1 停止判据盲测：判定适配器（PLAN.md 第 5 节）。

只接收分支得分数组，调用原分析代码出判定；不导入 bt_pop，也看不到总体、权重或真值。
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

import p3m_e1 as M          # noqa: E402  MLP 原分析
import cap_analysis as CA   # noqa: E402  限容量原分析

LAM = 0.001
MLP_NBOOT = 200             # 只影响 analyze 里的描述性自助区间，不进入 UB、LB 与判定
QWEN_NBOOT = 10000          # 与 cap_dev1 的原分析相同（seed=1）


def sample_sha(G) -> str:
    return hashlib.sha256(np.ascontiguousarray(G, dtype=np.float64).tobytes()).hexdigest()[:16]


def mlp_fams(G: np.ndarray) -> list[dict]:
    """(家族, 2, 3, 未来) 的分支得分 → p3m_e1 的家族记录格式（动作顺序 A、B、K）。描述字段填 0，不进入判定。"""
    key = str(LAM)
    fams = []
    for i in range(G.shape[0]):
        g = G[i]
        rows = [dict(k=k, s=s, a=a, G={key: float(g[s, a, k])})
                for k in range(g.shape[2]) for s in range(2) for a in range(3)]
        fams.append(dict(fid=i, rows=rows, match_scores=[[0.0, 0.0], [0.0, 0.0]], twin_param_l2=0.0,
                         readout_l2=0.0))
    return fams


def decide_mlp(G: np.ndarray) -> dict:
    s = M.analyze(mlp_fams(G), LAM, n_boot=MLP_NBOOT)['summary']
    return dict(verdict=M.verdict(s).split(':')[0], UB=s['UB'], LB=s['LB'], upper_mean=s['upper_mean'],
                lower_mean=s['crossfit_lower_mean'], plug_in_mean=s['plug_in_mean'],
                confirmed=int(s['reversal_confirmed_halves']), found=int(s['reversal_found_halves']),
                reversal_rate=s['reversal_rate'])


def decide_qwen(G: np.ndarray) -> dict:
    """cap_analysis.analyze 中 E1 一段的原写法（前缀顺序即输入顺序）。"""
    rows = [CA.e1(G[i]) for i in range(G.shape[0])]
    L = np.array([[r['LB'], r['UB'], r['M_hat']] for r in rows])
    B = CA.boot_means(L, QWEN_NBOOT, seed=1)
    lb_lo, ub_hi = float(np.quantile(B[:, 0], 0.05)), float(np.quantile(B[:, 1], 0.95))
    if ub_hi < CA.DELTA:
        v = 'STOP'
    elif lb_lo > CA.DELTA:
        v = 'GO_E2'
    else:
        v = 'UNDECIDED'
    return dict(verdict=v, decision='STOP' if v == 'STOP' else 'CONTINUE', LB=float(L[:, 0].mean()),
                LB_lower95=lb_lo, UB=float(L[:, 1].mean()), UB_upper95=ub_hi, M_hat=float(L[:, 2].mean()),
                verified=int(sum(r['verified_reversal'] for r in rows)),
                unsettled=int(sum(r['unsettled'] for r in rows)))


DECIDE = {(64, 2, 3, 16): decide_mlp, (8, 2, 3, 4): decide_qwen,     # 由每轮数组的形状认出原判定程序
          (32, 2, 3, 4): decide_qwen}                                 # PLAN_32.md：每轮 32 个前缀


def analyse_batch(task) -> dict:
    """分析进程的入口：task =（不透明编号，轮号列表，分支得分数组）。"""
    code, reps, arr = task
    decide = DECIDE[tuple(arr.shape[1:])]
    out = [dict(code=code, rep=int(r), sha=sample_sha(G), **decide(G)) for r, G in zip(reps, arr)]
    return dict(records=out, blind='bt_pop' not in sys.modules)
