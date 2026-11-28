"""Pause3 Qwen 语言阶段运行入口（实验设计 §6；锁定规则见 PLAN.md）。

  python p3q_run.py reload      --out runs/reload_check
  python p3q_run.py eligibility --out runs/eligibility
  python p3q_run.py e1 --stage dev --prefixes 0:4 --futures 4 --cost runs/eligibility/cost_model.json --out runs/e1_dev
  python p3q_run.py analyze runs/e1_dev [--write-confirm config_confirm.json]

环境变量 P3Q_MODEL（Qwen3-0.6B-Base 目录）、P3Q_ROLES（角色清单目录）。官方盲测不加载。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3q_model as M  # noqa: E402
import p3q_stream as S  # noqa: E402
from p3q_stream import A, B, K, TASKS  # noqa: E402

T, WARMUP = 24, 40
P_PRIORITY = 0.5
LAMS = (0.0, 0.001, 0.002)
WARM_STREAM, PREFIX_STREAM = 0, 0


def log(msg: str):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), msg, flush=True)


def jdump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')


class Ctx:
    def __init__(self, stage: str, eval_prefix: str | None = None, masked: bool = False):
        from tokenizers import Tokenizer
        M.set_determinism()
        self.device = os.environ.get('P3Q_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = os.environ['P3Q_MODEL']
        self.model, self.ad = M.load_model(self.model_dir, self.device)
        tok = Tokenizer.from_file(str(Path(self.model_dir) / 'tokenizer.json'))
        self.pools = S.Pools(Path(os.environ['P3Q_ROLES']), stage, tok, eval_prefix)
        self.stage = stage
        self.panels = {t: (M.Panel(self.pools.eval_q[t], self.device), M.Panel(self.pools.eval_d[t], self.device))
                       for t in TASKS}
        if masked:
            self.masked = {t: M.Panel([dict(r, ids=r['ids_masked']) for r in self.pools.eval_q[t]], self.device)
                           for t in TASKS}
        self.match = {t: M.Panel(self.pools.match[t], self.device) for t in TASKS}

    def panel_meta(self):
        return {t: dict(q=[[r['id'], r['group'], r['label']] for r in self.pools.eval_q[t]],
                        d=[[r['id'], r['group'], r['label']] for r in self.pools.eval_d[t]]) for t in TASKS}

    # ---- 评估者 ----------------------------------------------------------------------------------------------
    def evaluate(self, st, den=None, bits=False) -> dict:
        out = {}
        for task, nm in ((A, 'A'), (B, 'B')):
            pq, pd = self.panels[TASKS[task]]
            cq, cd = pq.correct(self.model, self.ad, st), pd.correct(self.model, self.ad, st)
            out[f'q_{nm}'] = M.balanced_accuracy(cq, pq.labels)
            out[f'acc_{nm}'] = float(cq.mean())
            if den is None:
                out[f'd_{nm}'], out[f'd_{nm}_num'], out[f'd_{nm}_den'] = 0.0, 0, int(cd.sum())
                out[f'_den_{nm}'] = cd
            else:
                dm = den[nm]
                num = int((dm & ~cd).sum())
                out[f'd_{nm}'], out[f'd_{nm}_num'], out[f'd_{nm}_den'] = num / max(int(dm.sum()), 1), num, int(dm.sum())
            if bits:
                out[f'cq_{nm}'] = np.packbits(cq).tobytes().hex()
                out[f'cd_{nm}'] = np.packbits(cd).tobytes().hex()
        return out

    def feedback(self, before, after, sc, prefix, stream, t) -> dict:
        acc, ids = [], []
        for task in (A, B):
            items = self.pools.feedback_batch(task, sc, prefix, stream, t)
            p = M.Panel(items, self.device)
            acc += [float(p.correct(self.model, self.ad, before).mean()), float(p.correct(self.model, self.ad, after).mean())]
            ids.append([r['id'] for r in items])
        return dict(acc=acc, ids=ids)

    def match_scores(self, st):
        return [M.balanced_accuracy(self.match[t].correct(self.model, self.ad, st), self.match[t].labels) for t in TASKS]

    def write(self, st, mbs, bit):
        return M.write(self.model, self.ad, st, S.as_minibatches(mbs), bit)

    def warmup(self, sc, prefix):
        seed = S.init_seed(sc, prefix)
        st = M.AdState.init(self.ad, seed)
        batches, infos = [], []
        for i in range(WARMUP):
            task = A if i % 2 == 0 else B
            mbs = self.pools.write_batch(task, sc, prefix, WARM_STREAM, i, warm=True)
            st, info = self.write(st, mbs, S.order_bit(sc, prefix, WARM_STREAM, -1 - i))
            batches.append((task, mbs))
            infos.append(dict(task=task, **{k: info[k] for k in ('seconds', 'tokens')}))
        return seed, st, batches, infos


def utility(ev, cost_units, lam):
    return P_PRIORITY * ev['q_A'] + (1 - P_PRIORITY) * ev['q_B'] - (ev['d_A'] + ev['d_B']) / 2 - lam * cost_units


def scalars(ev):
    return {k: v for k, v in ev.items() if not k.startswith('_')}


# ---- 写入重载核对 ---------------------------------------------------------------------------------------------
def cmd_reload(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx('dev')
    sc, prefix = S.STAGE_CODE['reload'], 0
    res = dict(checks={})
    fd0 = M.frozen_digest(ctx.model)
    st = M.AdState.init(ctx.ad, S.init_seed(sc, prefix))
    fixed = M.Panel(ctx.pools.probes['boolq'] + ctx.pools.probes['wic'], ctx.device)
    base_margin = fixed.margins(ctx.model, ctx.ad, st)
    ad = ctx.ad                                                           # U=0 时与原底座逐位相同
    layer = ctx.model.model.layers[M.LAYER].mlp
    layer.down_proj = ad.base
    with torch.no_grad():
        raw = np.zeros(len(fixed.items), dtype=np.float32)
        for idx, (ids, att, last) in fixed.chunks:
            z = M.yes_no_logits(ctx.model, M.last_hidden(ctx.model, ids, att, last))
            raw[idx] = (z[:, 0] - z[:, 1]).cpu().numpy()
    layer.down_proj = ad
    res['checks']['zero_adapter_equals_base'] = bool(np.array_equal(raw, base_margin))
    for t in range(1, 7):
        task = A if t % 2 == 1 else B
        st, _ = ctx.write(st, ctx.pools.write_batch(task, sc, prefix, 0, t), S.order_bit(sc, prefix, 0, t))
    mbs = ctx.pools.write_batch(A, sc, prefix, 0, 7)
    m1 = fixed.margins(ctx.model, ctx.ad, st)
    nxt, _ = ctx.write(st, mbs, 0)
    nxt_again, _ = ctx.write(st, mbs, 0)
    other, _ = ctx.write(st, mbs, 1)
    res['checks']['write_repeatable'] = nxt.digest() == nxt_again.digest()
    res['checks']['orders_differ'] = nxt.digest() != other.digest()
    res['twin_l2'] = nxt.l2_to(other)
    keep = st.clone()
    res['checks']['keep_unchanged'] = keep.digest() == st.digest()
    fd1 = M.frozen_digest(ctx.model)
    res['checks']['frozen_unchanged_by_writes'] = fd0 == fd1
    torch.save(st.to_cpu(), out / 'state.pt')
    meta = dict(state_sha=st.digest(), step=st.step, next_stream_step=7, pending_feedback=[], selector=None,
                frozen_sha=fd1, margins_sha=S.sha(m1.tobytes()), next_update_sha=nxt.digest())
    jdump(out / 'saved_meta.json', meta)
    del ctx.model, ctx.ad, ctx.panels, fixed
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model2, ad2 = M.load_model(os.environ['P3Q_MODEL'], ctx.device)
    st2 = M.AdState.from_cpu(torch.load(out / 'state.pt'), ctx.device)
    fixed2 = M.Panel(ctx.pools.probes['boolq'] + ctx.pools.probes['wic'], ctx.device)
    m2 = fixed2.margins(model2, ad2, st2)
    nxt2, _ = M.write(model2, ad2, st2, S.as_minibatches(mbs), 0)
    res['checks']['state_reloaded'] = st2.digest() == meta['state_sha']
    res['checks']['logits_after_reload'] = bool(np.array_equal(m1, m2))
    res['checks']['next_update_after_reload'] = nxt2.digest() == meta['next_update_sha']
    res['checks']['frozen_after_reload'] = M.frozen_digest(model2) == fd1
    res['passed'] = all(res['checks'].values())
    res['device'] = torch.cuda.get_device_name() if ctx.device == 'cuda' else 'cpu'
    jdump(out / 'reload_check.json', res)
    log(f"reload check: {res['checks']} passed={res['passed']}")
    if not res['passed']:
        sys.exit(1)


# ---- 任务资格 -------------------------------------------------------------------------------------------------
def pol(name, t):
    return dict(keep=K, A=A, B=B, alt=(A if t % 2 == 1 else B))[name]


def cmd_eligibility(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx('dev', masked=True)
    sc = S.STAGE_CODE['eligibility']
    prefixes = list(range(100, 100 + a.prefixes))
    recs, writes = [], []
    for prefix in prefixes:
        st0 = M.AdState.init(ctx.ad, S.init_seed(sc, prefix))
        base = scalars(ctx.evaluate(st0))
        seed, st_w, _, winfo = ctx.warmup(sc, prefix)
        writes += [dict(w, policy='warmup', prefix=prefix) for w in winfo]
        ev_w = ctx.evaluate(st_w)
        den = {nm: ev_w[f'_den_{nm}'] for nm in ('A', 'B')}
        masked = {}
        for task, nm in ((A, 'A'), (B, 'B')):
            p = ctx.masked[TASKS[task]]
            masked[nm] = M.balanced_accuracy(p.correct(ctx.model, ctx.ad, st_w), p.labels)
        rec = dict(prefix=prefix, seed=seed, base=base, warm=scalars(ev_w), masked_warm=masked, policies={})
        for name in ('keep', 'A', 'B', 'alt'):
            st, n_w, curve = st_w, 0, []
            for t in range(1, T + 1):
                act = pol(name, t)
                if act != K:
                    st, info = ctx.write(st, ctx.pools.write_batch(act, sc, prefix, 0, t), S.order_bit(sc, prefix, 0, t))
                    n_w += 1
                    writes.append(dict(task=act, seconds=info['seconds'], tokens=info['tokens'], policy=name,
                                       prefix=prefix))
                if t % 6 == 0 and (name != 'keep' or t == T):
                    curve.append(dict(step=t, **scalars(ctx.evaluate(st, den))))
            rec['policies'][name] = dict(n_writes=n_w, final=curve[-1], curve=curve)
            log(f"eligibility prefix {prefix} {name}: " + json.dumps({k: round(curve[-1][k], 4) for k in
                                                                     ('q_A', 'q_B', 'd_A', 'd_B')}))
        recs.append(rec)
        with open(out / 'prefixes.jsonl', 'a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(rec) + '\n')
    cost = fit_cost(writes)
    jdump(out / 'cost_model.json', cost)
    with open(out / 'writes.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for w in writes:
            f.write(json.dumps(w) + '\n')
    summ = eligibility_summary(recs)
    summ['cost_model'] = cost
    jdump(out / 'summary.json', summ)
    log('eligibility: ' + json.dumps(summ['criteria']))


def fit_cost(writes) -> dict:
    """每动作的设备耗时线性模型 秒 = a + b·token；一单位 = 交替写流中等量 A/B 写入的平均耗时（PLAN.md §2.3）。"""
    ws = [w for w in writes if w['policy'] != 'warmup']
    model = {}
    for task in (A, B):
        x = np.array([w['tokens'] for w in ws if w['task'] == task], float)
        y = np.array([w['seconds'] for w in ws if w['task'] == task], float)
        b, a0 = np.polyfit(x, y, 1)
        model[S.NAMES[task]] = dict(a=float(a0), b=float(b), n=len(x), mean_seconds=float(y.mean()),
                                    mean_tokens=float(x.mean()))
    alt = [w['seconds'] for w in ws if w['policy'] == 'alt']
    return dict(per_action=model, unit_seconds=float(np.mean(alt)), n_alt=len(alt))


def cost_units(cost, task, tokens) -> float:
    m = cost['per_action'][S.NAMES[task]]
    return (m['a'] + m['b'] * tokens) / cost['unit_seconds']


def eligibility_summary(recs) -> dict:
    mean = lambda f: float(np.mean([f(r) for r in recs]))  # noqa: E731
    warm = [mean(lambda r: r['warm']['q_A']), mean(lambda r: r['warm']['q_B'])]
    masked = [mean(lambda r: r['masked_warm']['A']), mean(lambda r: r['masked_warm']['B'])]
    fin = {p: {k: mean(lambda r, p=p, k=k: r['policies'][p]['final'][k]) for k in ('q_A', 'q_B', 'd_A', 'd_B')}
           for p in ('keep', 'A', 'B', 'alt')}
    gA, gB = fin['A']['q_A'] - fin['keep']['q_A'], fin['B']['q_B'] - fin['keep']['q_B']
    holders = [p for p in ('A', 'B', 'alt') if fin[p]['d_A'] <= 0.05 and fin[p]['d_B'] <= 0.05]
    crit = dict(warm_balanced=warm, warm_ok=all(x >= 0.60 for x in warm),
                masked=masked, context_gain=[warm[0] - masked[0], warm[1] - masked[1]],
                context_ok=(warm[0] - masked[0] >= 0.03 and warm[1] - masked[1] >= 0.03),
                gain_A=gA, gain_B=gB, gain_ok=(gA >= 0.02 and gB >= 0.02), damage_holders=holders,
                damage_ok=bool(holders))
    crit['passed'] = bool(crit['warm_ok'] and crit['context_ok'] and crit['gain_ok'] and crit['damage_ok'])
    base = [mean(lambda r: r['base']['q_A']), mean(lambda r: r['base']['q_B'])]
    return dict(n_prefixes=len(recs), base_balanced=base, final=fin, criteria=crit)


# ---- E1 -------------------------------------------------------------------------------------------------------
def cmd_e1(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cost = json.loads(Path(a.cost).read_text(encoding='utf-8'))
    ctx = Ctx(a.stage, 'E1' if a.stage == 'confirm' else None)
    sc = S.STAGE_CODE[a.stage]
    lo, hi = map(int, a.prefixes.split(':'))
    fam_path = out / 'families.jsonl'
    done = set()
    if fam_path.exists():
        done = {json.loads(x)['fid'] for x in fam_path.read_text(encoding='utf-8').splitlines() if x.strip()}
    meta = dict(stage=a.stage, stage_code=sc, prefixes=a.prefixes, futures=a.futures, lams=LAMS, p=P_PRIORITY,
                manifest_sha=ctx.pools.manifest_sha, items_sha=ctx.pools.items_sha, cost_model=cost,
                panels=ctx.panel_meta(), device=torch.cuda.get_device_name() if ctx.device == 'cuda' else 'cpu')
    jdump(out / 'meta.json', meta)
    for prefix in range(lo, hi):
        if prefix in done:
            continue
        t0 = time.time()
        seed, st_w, warm_batches, _ = ctx.warmup(sc, prefix)
        ev_w = ctx.evaluate(st_w)
        den = {nm: ev_w[f'_den_{nm}'] for nm in ('A', 'B')}
        batches = {(t, task): ctx.pools.write_batch(task, sc, prefix, PREFIX_STREAM, t)
                   for t in range(1, 9) for task in (A, B)}
        st, acts, fbs, c_prefix = st_w, {}, {}, 0.0
        for t in range(1, 7):
            act = A if t % 2 == 1 else B
            new, info = ctx.write(st, batches[(t, act)], S.order_bit(sc, prefix, PREFIX_STREAM, t))
            fbs[t] = ctx.feedback(st, new, sc, prefix, PREFIX_STREAM, t)
            acts[t], st = act, new
            c_prefix += cost_units(cost, act, info['tokens'])
        a7 = A if prefix % 2 == 0 else B
        acts[7] = a7
        twins, infos7 = zip(*[ctx.write(st, batches[(7, a7)], bit) for bit in (0, 1)])
        c_prefix += cost_units(cost, a7, infos7[0]['tokens'])
        fb7 = [ctx.feedback(st, tw, sc, prefix, PREFIX_STREAM, 7) for tw in twins]
        digests = [S.public_history_digest(ctx.pools.manifest_sha, sc, prefix, 8, seed, P_PRIORITY, warm_batches,
                                           batches, acts, {**fbs, 7: fb7[s]}) for s in (0, 1)]
        assert digests[0] == digests[1], f'prefix {prefix}: twin public histories differ'
        R = [M.readout(ctx.model, ctx.ad, tw, ctx.pools.probes).tolist() for tw in twins]
        Rid = [M.readout(ctx.model, ctx.ad, tw, ctx.pools.probes, keep_identity=True).tolist() for tw in twins]
        match = [ctx.match_scores(tw) for tw in twins]
        pre = [scalars(ctx.evaluate(tw, den)) for tw in twins]
        rows, fut_sha = [], []
        tok8 = {act: sum(len(r['ids']) for mb in batches[(8, act)] for r in mb) for act in (A, B)}
        for k in range(a.futures):
            stream = 1000 + k
            fb = {t: ctx.pools.write_batch(A if t % 2 == 1 else B, sc, prefix, stream, t) for t in range(9, T + 1)}
            bits = {t: S.order_bit(sc, prefix, stream, t) for t in range(8, T + 1)}
            fut_sha.append(S.sha(json.dumps([[t, [r['id'] for mb in fb[t] for r in mb]] for t in sorted(fb)]).encode(),
                                 json.dumps(bits, sort_keys=True).encode()))
            for s in (0, 1):
                for act in (A, B, K):
                    th, n_w, cu = twins[s], 7, c_prefix
                    if act != K:
                        th, _ = ctx.write(th, batches[(8, act)], bits[8])
                        n_w += 1
                        cu += cost_units(cost, act, tok8[act])
                    post8 = scalars(ctx.evaluate(th, den))
                    for t in range(9, T + 1):
                        at = A if t % 2 == 1 else B
                        th, info = ctx.write(th, fb[t], bits[t])
                        n_w += 1
                        cu += cost_units(cost, at, info['tokens'])
                    ev = scalars(ctx.evaluate(th, den, bits=True))
                    rows.append(dict(fid=prefix, k=k, s=s, a=act, n_writes=n_w, cost_units=cu, **ev,
                                     G={str(l): utility(ev, cu, l) for l in LAMS},
                                     post8={x: post8[x] for x in ('q_A', 'q_B', 'd_A', 'd_B')},
                                     pre={x: pre[s][x] for x in ('q_A', 'q_B', 'd_A', 'd_B')},
                                     state_sha=th.digest()))
            log(f'prefix {prefix} future {k} done ({time.time() - t0:.0f} s)')
        assert len(set(fut_sha)) == a.futures
        l2 = twins[0].l2_to(twins[1])
        rec = dict(fid=prefix, seed=seed, forced7=S.NAMES[a7], public_history_sha=digests[0], future_sha=fut_sha,
                   match_scores=match, twin_param_l2=float(np.sqrt(l2['U'] ** 2 + l2['V'] ** 2)), twin_l2=l2,
                   readout=R, readout_identity=Rid, readout_l2=float(np.linalg.norm(np.subtract(R[0], R[1]))),
                   warm=scalars(ev_w), warm_den_bits={nm: np.packbits(den[nm]).tobytes().hex() for nm in den},
                   pre=pre, seconds=time.time() - t0, rows=rows)
        with open(fam_path, 'a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(rec) + '\n')
        log(f'prefix {prefix} complete in {time.time() - t0:.0f} s; twin l2 {rec["twin_param_l2"]:.3e}')


# ---- 分析 -----------------------------------------------------------------------------------------------------
def size_rule(s: dict, delta: float = 0.01) -> dict:
    """PLAN.md §3.3：确认组前缀数 N=clip(ceil((1.96 s/0.005)^2), 8, 32)；每前缀未来数取 {4,8,16} 中使预计前缀内
    松弛 ≤ δ/2 的最小值，都不满足取 16。"""
    from scipy import stats
    sd = max(s['sd_plug_in'], s['sd_upper'])
    n = int(np.clip(np.ceil((1.96 * sd / 0.005) ** 2), 8, 32))
    slack = s['upper_mean'] - s['plug_in_mean']
    q0 = stats.t.ppf(1 - 0.05 / 8, s['n_futures'] - 1)
    fut = 16
    for F in (4, 8, 16):
        if slack * (stats.t.ppf(1 - 0.05 / 8, F - 1) / q0) * np.sqrt(s['n_futures'] / F) <= delta / 2:
            fut = F
            break
    return dict(prefixes=n, futures=fut, sd_used=sd, slack_dev=slack)


def cmd_analyze(a):
    sys.path.insert(0, str(HERE.parent / 'mlp'))
    import p3m_e1 as E
    run = Path(a.run)
    fams = [json.loads(x) for x in (run / 'families.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    fams.sort(key=lambda r: r['fid'])
    meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
    res = {}
    for lam in LAMS:
        r = E.analyze(fams, lam)
        r['summary']['verdict'] = E.verdict(r['summary'])
        res[str(lam)] = r
    main = res['0.001']['summary']
    out = dict(stage=meta['stage'], n_prefixes=len(fams), verdict=main['verdict'], size_rule=size_rule(main),
               summary={k: v['summary'] for k, v in res.items()}, families=res['0.001']['families'],
               twin_l2=[fm['twin_l2'] for fm in fams], match_scores=[fm['match_scores'] for fm in fams])
    jdump(run / 'analysis.json', out)
    print(json.dumps({k: main[k] for k in ('n_families', 'n_futures', 'plug_in_mean', 'crossfit_selectable_mean',
                                           'LB', 'UB', 'reversal_rate', 'reversal_confirmed_halves',
                                           'keep_best_rate', 'best_action_counts', 'winner_margin_median',
                                           'twin_param_l2_median')}, indent=1, ensure_ascii=False))
    print('verdict:', main['verdict'])
    print('size rule:', out['size_rule'])
    if a.write_confirm:
        jdump(Path(a.write_confirm), dict(prefixes=out['size_rule']['prefixes'], futures=out['size_rule']['futures'],
                                          from_run=str(run), dev_verdict=main['verdict']))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('reload')
    r.add_argument('--out', required=True)
    e = sub.add_parser('eligibility')
    e.add_argument('--out', required=True)
    e.add_argument('--prefixes', type=int, default=4)
    x = sub.add_parser('e1')
    x.add_argument('--stage', required=True, choices=('dev', 'confirm'))
    x.add_argument('--prefixes', required=True)
    x.add_argument('--futures', type=int, required=True)
    x.add_argument('--cost', required=True)
    x.add_argument('--out', required=True)
    z = sub.add_parser('analyze')
    z.add_argument('run')
    z.add_argument('--write-confirm')
    a = ap.parse_args()
    dict(reload=cmd_reload, eligibility=cmd_eligibility, e1=cmd_e1, analyze=cmd_analyze)[a.cmd](a)


if __name__ == '__main__':
    main()
