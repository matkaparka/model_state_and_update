"""E1：正常训练产生的状态有多少可利用的选择余量（实验设计 §5 E1；锁定规则见 PLAN.md §3）。

  python p3m_e1.py run     --split dev --families 0:16 --futures 8 --lr 0.05 --variant order --out runs/e1_dev
  python p3m_e1.py analyze runs/e1_dev [--lam 0.001]

run 对每个家族：预热 → 第 1–6 步交替写 → 第 7 步强制写（家族间平衡）→ 两种小批顺序给出孪生状态甲/乙（公开历史散列
须相同）→ 每份未来 k 在两状态上各执行 A/B/K，再按 π0（第 9 步写 A、第 10 步写 B……至第 24 步）走到流末评分。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3m_core as C  # noqa: E402

LAMS = (0.0, 0.001, 0.002)
TIE_ORDER = (C.K, C.A, C.B)          # 平手顺序：保持、写 A、写 B


# ---- 运行 -------------------------------------------------------------------------------------------------------
def build_twins(fam: C.Family, lr: float, variant: str):
    th_w = C.warmup(fam, lr, variant)
    th, acts, fb = th_w, {}, {}
    for t in range(1, 7):
        a = C.A if t % 2 == 1 else C.B
        X, y = C.stream_batch(fam, C.PREFIX, t, a)
        new = C.write(th, a, X, y, lr, C.order_bit(fam, C.PREFIX, t), variant)
        fb[t], acts[t], th = C.feedback(fam, C.PREFIX, t, th, new), a, new
    a7 = fam.forced7
    X7, y7 = C.stream_batch(fam, C.PREFIX, 7, a7)
    acts[7] = a7
    twins = [C.write(th, a7, X7, y7, lr, bit, variant) for bit in (0, 1)]
    fbs = [{**fb, 7: C.feedback(fam, C.PREFIX, 7, th, tw)} for tw in twins]
    digests = [C.public_history_digest(fam, 8, acts, f, {}) for f in fbs]
    return th_w, th, twins, digests


def future_digest(fam: C.Family, k: int, pan: C.Panels) -> str:
    st = 1000 + k
    parts = [pan.digest().encode(), C.arr_bytes([C.order_bit(fam, st, t) for t in range(8, C.T + 1)])]
    for t in range(9, C.T + 1):
        a = C.A if t % 2 == 1 else C.B
        X, y = C.stream_batch(fam, st, t, a)
        parts.append(C.arr_bytes(X, y))
    return C.sha(*parts)


def run_family(args) -> dict:
    split, fid, n_fut, lr, variant, curves = args
    t0 = time.perf_counter()
    fam = C.make_family(split, fid)
    th_w, th6, twins, digests = build_twins(fam, lr, variant)
    assert digests[0] == digests[1], f'family {fid}: twin public histories differ'
    match = []
    for tw in twins:
        sc = []
        for task in (C.A, C.B):
            X = C.sample_x(fam, C.rng(C.PURPOSE['match'], split, fid, C.PREFIX, task), C.MATCH_N, fam.end_pos())
            sc.append(C.accuracy(tw, X, C.labels(fam, X, task), task))
        match.append(sc)
    R = [C.readout(tw, fam.anchors).tolist() for tw in twins]
    Rid = [C.readout(tw, fam.anchors, keep_identity=True).tolist() for tw in twins]
    rows, fut_digests, curves_out = [], [], []
    X8 = {a: C.stream_batch(fam, C.PREFIX, 8, a) for a in (C.A, C.B)}
    n_prefix_writes = 7
    write_ns = []
    for k in range(n_fut):
        st = 1000 + k
        pan = C.make_panels(fam, st, th_w)
        fut_digests.append(future_digest(fam, k, pan))
        for s in (0, 1):
            pre = C.evaluate(twins[s], pan)
            for a in C.ACTIONS:
                th, n_w = twins[s], n_prefix_writes
                if a != C.K:
                    t1 = time.perf_counter_ns()
                    th = C.write(th, a, *X8[a], lr, C.order_bit(fam, st, 8), variant)
                    write_ns.append(time.perf_counter_ns() - t1)
                    n_w += 1
                th = C.from_bytes(C.to_bytes(th))            # 写后从保存的参数重开
                post8 = C.evaluate(th, pan)
                curve = []
                for t in range(9, C.T + 1):
                    at = C.A if t % 2 == 1 else C.B
                    X, y = C.stream_batch(fam, st, t, at)
                    th = C.from_bytes(C.to_bytes(C.write(th, at, X, y, lr, C.order_bit(fam, st, t), variant)))
                    n_w += 1
                    if curves:
                        ev_t = C.evaluate(th, pan)
                        curve.append([ev_t['q_A'], ev_t['q_B'], ev_t['d_A'], ev_t['d_B']])
                ev = C.evaluate(th, pan)
                row = dict(fid=fid, k=k, s=s, a=a, n_writes=n_w, **ev,
                           G={str(l): C.utility(ev, fam.p, n_w, l) for l in LAMS},
                           post8={x: post8[x] for x in ('q_A', 'q_B', 'd_A', 'd_B')},
                           pre={x: pre[x] for x in ('q_A', 'q_B', 'd_A', 'd_B')})
                rows.append(row)
                if curves:
                    curves_out.append(dict(fid=fid, k=k, s=s, a=a, curve=curve))
    assert len(set(fut_digests)) == n_fut, f'family {fid}: futures are not distinct'
    diff = float(np.linalg.norm(twins[0] - twins[1]))
    return dict(fid=fid, split=split, p=fam.p, cos=fam.cos, start_pos=fam.start_pos, forced7=fam.forced7,
                public_history_sha=digests[0], future_sha=fut_digests, match_scores=match,
                twin_param_l2=diff, readout=R, readout_identity=Rid,
                readout_l2=float(np.linalg.norm(np.subtract(R[0], R[1]))),
                warm_eval=C.evaluate(th_w, C.make_panels(fam, 999, th_w)),
                write_ms_mean=float(np.mean(write_ns) / 1e6) if write_ns else None,
                seconds=time.perf_counter() - t0, rows=rows, curves=curves_out)


def parse_range(s: str) -> list[int]:
    a, b = s.split(':')
    return list(range(int(a), int(b)))


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = C.SPLIT[a.split]
    fids = parse_range(a.families)
    jobs = [(split, f, a.futures, a.lr, a.variant, a.curves) for f in fids]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_family, jobs, chunksize=1):
            res.append(r)
    res.sort(key=lambda r: r['fid'])
    meta = dict(split=a.split, split_code=split, families=a.families, futures=a.futures, lr=a.lr,
                variant=a.variant, lams=LAMS, n_continuations=sum(len(r['rows']) for r in res),
                seconds=round(time.time() - t0, 2), code_sha=code_digest())
    with open(out / 'families.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(meta, indent=1))


def code_digest() -> str:
    parts = [p.read_bytes().replace(b'\r\n', b'\n') for p in sorted(HERE.glob('p3m_*.py'))]
    return C.sha(*parts)


# ---- 分析 -------------------------------------------------------------------------------------------------------
def argmax_tie(v: np.ndarray) -> int:
    """按平手顺序 K、A、B 取最大者（完全相等时保持优先）。"""
    best = None
    for a in TIE_ORDER:
        if best is None or v[a] > v[best]:
            best = a
    return best


def headroom(mu: np.ndarray, w=None) -> float:
    """Δ = E_s max_a μ_sa − max_a E_s μ_sa；mu 形状 (S, A)，状态权重默认等权。"""
    w = np.full(mu.shape[0], 1 / mu.shape[0]) if w is None else np.asarray(w)
    return float(w @ mu.max(1) - (w @ mu).max())


def load(run: Path):
    fams = [json.loads(x) for x in (run / 'families.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
    return fams, meta


def g_array(fams, lam: float) -> np.ndarray:
    nf, nk = len(fams), max(r['k'] for r in fams[0]['rows']) + 1
    G = np.full((nf, 2, 3, nk), np.nan)
    for i, fm in enumerate(fams):
        for r in fm['rows']:
            G[i, r['s'], r['a'], r['k']] = r['G'][str(lam)]
    assert not np.isnan(G).any()
    return G


def family_bounds(D: np.ndarray, alpha: float = 0.05):
    """一个家族内 4 个配对差 D_sa=μ_sa−μ_sK（s∈甲乙，a∈A,B）的同时 t 区间（Bonferroni，双侧）。
    D 形状 (2, 2, n_fut)。返回 (lo, hi)，形状 (2, 3)，K 列为 0。"""
    n = D.shape[-1]
    m, sd = D.mean(-1), D.std(-1, ddof=1)
    q = stats.t.ppf(1 - alpha / (2 * 4), n - 1)
    lo = np.zeros((2, 3))
    hi = np.zeros((2, 3))
    lo[:, :2], hi[:, :2] = m - q * sd / np.sqrt(n), m + q * sd / np.sqrt(n)
    return lo, hi


def analyze(fams, lam: float = 0.001, alpha: float = 0.05, n_boot: int = 20000, seed: int = 7) -> dict:
    G = g_array(fams, lam)                                   # (F, S, A, K)
    nf, _, _, nk = G.shape
    D = G - G[:, :, [C.K], :]                                # 相对保持的配对差（共同未来）
    mu = D.mean(-1)                                          # (F, S, A)
    half = nk // 2
    halves = (np.arange(half), np.arange(half, nk))
    per = []
    for i in range(nf):
        m = mu[i]
        best = [argmax_tie(m[s]) for s in (0, 1)]
        hist_best = argmax_tie(m.mean(0))
        srt = np.sort(m, axis=1)
        rec = dict(fid=fams[i]['fid'], plug_in=headroom(m), best=[C.NAMES[b] for b in best],
                   hist_best=C.NAMES[hist_best], reversal=best[0] != best[1],
                   keep_best=[b == C.K for b in best], margin=(srt[:, -1] - srt[:, -2]).tolist(),
                   mu={C.NAMES[a]: m[:, a].tolist() for a in C.ACTIONS},
                   sd_future={C.NAMES[a]: D[i, :, a, :].std(-1, ddof=1).tolist() for a in (C.A, C.B)})
        # 交叉评分：一半未来选，另一半评分，再交换
        sel, cons, found, confirmed = [], [], 0, 0
        for x, y in ((0, 1), (1, 0)):
            mx, my = D[i][..., halves[x]].mean(-1), D[i][..., halves[y]].mean(-1)
            a_s = [argmax_tie(mx[s]) for s in (0, 1)]
            a_h = argmax_tie(mx.mean(0))
            v_state = np.mean([my[s, a_s[s]] for s in (0, 1)])
            sel.append(v_state - np.mean([my[s, a_h] for s in (0, 1)]))
            cons.append(v_state - my.mean(0).max())
            if a_s[0] != a_s[1]:
                found += 1
                confirmed += int(my[0, a_s[0]] > my[0, a_s[1]] and my[1, a_s[1]] > my[1, a_s[0]])
        rec.update(crossfit_selectable=float(np.mean(sel)), crossfit_lower=float(np.mean(cons)),
                   reversal_found_halves=found, reversal_confirmed_halves=confirmed)
        lo, hi = family_bounds(D[i][:, :2, :], alpha)
        rec['upper'] = float(np.mean(hi.max(1)) - max(0.0, lo.mean(0).max()))
        rec['lower_strict'] = float(np.mean(np.maximum(lo.max(1), 0)) - hi.mean(0).max())
        rec['half_width'] = float(np.mean((hi - lo)[:, :2]) / 2)
        ms = np.array(fams[i]['match_scores'])
        rec['matched_1pp'] = bool(np.all(np.abs(ms[0] - ms[1]) <= 0.01))
        rec['twin_param_l2'] = fams[i]['twin_param_l2']
        rec['readout_l2'] = fams[i]['readout_l2']
        per.append(rec)

    def tb(x, side):
        x = np.asarray(x, float)
        if len(x) < 2:
            return float('nan')
        q = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return float(x.mean() + q) if side == 'upper' else float(x.mean() - q)

    g = np.random.default_rng(seed)
    idx = g.integers(0, nf, (n_boot, nf))

    def boot(x):
        x = np.asarray(x, float)
        b = x[idx].mean(1)
        return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]

    col = lambda k: [r[k] for r in per]  # noqa: E731
    summary = dict(
        lam=lam, n_families=nf, n_futures=nk, n_continuations=int(G.size),
        plug_in_mean=float(np.mean(col('plug_in'))), plug_in_boot95=boot(col('plug_in')),
        crossfit_selectable_mean=float(np.mean(col('crossfit_selectable'))),
        crossfit_selectable_boot95=boot(col('crossfit_selectable')),
        crossfit_lower_mean=float(np.mean(col('crossfit_lower'))),
        LB=tb(col('crossfit_lower'), 'lower'),
        upper_mean=float(np.mean(col('upper'))), UB=tb(col('upper'), 'upper'),
        lower_strict_mean=float(np.mean(col('lower_strict'))),
        reversal_rate=float(np.mean(col('reversal'))),
        reversal_found_halves=int(np.sum(col('reversal_found_halves'))),
        reversal_confirmed_halves=int(np.sum(col('reversal_confirmed_halves'))),
        keep_best_rate=float(np.mean([kb for r in per for kb in r['keep_best']])),
        best_action_counts={nm: int(sum(b == nm for r in per for b in r['best'])) for nm in ('A', 'B', 'K')},
        winner_margin_median=float(np.median([m for r in per for m in r['margin']])),
        half_width_mean=float(np.mean(col('half_width'))),
        sd_future_median=float(np.median([v for r in per for a in ('A', 'B') for v in r['sd_future'][a]])),
        matched_1pp_share=float(np.mean(col('matched_1pp'))),
        twin_param_l2_median=float(np.median(col('twin_param_l2'))),
        readout_l2_median=float(np.median(col('readout_l2'))),
        sd_plug_in=float(np.std(col('plug_in'), ddof=1)), sd_upper=float(np.std(col('upper'), ddof=1)),
        sd_crossfit=float(np.std(col('crossfit_selectable'), ddof=1)),
    )
    m1 = [r for r in per if r['matched_1pp']]
    summary['matched_1pp_plug_in_mean'] = float(np.mean([r['plug_in'] for r in m1])) if m1 else None
    return dict(summary=summary, families=per)


def verdict(s: dict, delta: float = 0.01) -> str:
    if s['LB'] > delta and s['reversal_confirmed_halves'] > 0:
        return 'PASS: 余量下限超过 δ 且有经独立未来复核的同历史反转 → 进入 E2'
    if s['UB'] < delta:
        return 'STOP: 余量上限低于 δ → 这套菜单用最好的固定或公开历史规则收尾'
    return 'UNDECIDED: 区间跨 δ → 精度不足'


def size_rule(s: dict, delta: float = 0.01) -> dict:
    """PLAN.md §3.3：确认组家族数 N=clip(ceil((1.96 s/0.005)^2), 64, 256)，s 取开发家族逐家族余量估计与上限的
    较大标准差；每家族未来数取 {8,16,32,64} 中使预计家族内松弛（upper−plug_in 的均值，按 t 分位与 √n 缩放）
    不超过 δ/2 的最小值，都不满足取 64。"""
    sd = max(s['sd_plug_in'], s['sd_upper'])
    n = int(np.clip(np.ceil((1.96 * sd / 0.005) ** 2), 64, 256))
    slack8 = s['upper_mean'] - s['plug_in_mean']
    q8 = stats.t.ppf(1 - 0.05 / 8, s['n_futures'] - 1)
    fut = 64
    for F in (8, 16, 32, 64):
        qF = stats.t.ppf(1 - 0.05 / 8, F - 1)
        if slack8 * (qF / q8) * np.sqrt(s['n_futures'] / F) <= delta / 2:
            fut = F
            break
    return dict(families=n, futures=fut, sd_used=sd, slack_dev=slack8)


def cmd_analyze(a):
    run = Path(a.run)
    fams, meta = load(run)
    res = {}
    for lam in LAMS:
        r = analyze(fams, lam)
        r['summary']['verdict'] = verdict(r['summary'])
        res[str(lam)] = r
    main = res[str(a.lam)]['summary']
    out = dict(meta=meta, main_lam=a.lam, verdict=main['verdict'], size_rule=size_rule(main),
               summary={k: v['summary'] for k, v in res.items()}, families=res[str(a.lam)]['families'])
    (run / 'analysis.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                       newline='\n')
    s = main
    print(json.dumps({k: s[k] for k in ('n_families', 'n_futures', 'plug_in_mean', 'plug_in_boot95',
                                        'crossfit_selectable_mean', 'LB', 'UB', 'reversal_rate',
                                        'reversal_found_halves', 'reversal_confirmed_halves', 'keep_best_rate',
                                        'best_action_counts', 'winner_margin_median', 'half_width_mean',
                                        'sd_future_median', 'twin_param_l2_median', 'matched_1pp_share')},
                     indent=1, ensure_ascii=False))
    print('verdict:', main['verdict'])
    print('size rule:', out['size_rule'])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--split', required=True, choices=sorted(C.SPLIT))
    r.add_argument('--families', required=True)
    r.add_argument('--futures', type=int, default=8)
    r.add_argument('--lr', type=float, required=True)
    r.add_argument('--variant', default='order', choices=('order', 'one'))
    r.add_argument('--curves', action='store_true')
    r.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    r.add_argument('--out', required=True)
    z = sub.add_parser('analyze')
    z.add_argument('run')
    z.add_argument('--lam', type=float, default=0.001)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_analyze(a)


if __name__ == '__main__':
    main()
