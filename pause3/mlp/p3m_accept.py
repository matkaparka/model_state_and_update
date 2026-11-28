"""学习器验收与固定/公开历史规则（实验设计 §3「先验收学习器」；锁定规则见 PLAN.md §2）。

  python p3m_accept.py run   --split accept --families 0:16 --streams 4 --out runs/accept_dev
  python p3m_accept.py rules --split confirm --families 0:64 --streams 4 --lr 0.05 --out runs/rules_confirm

run：三个候选步长 {0.02, 0.05, 0.1} × 五条策略（保持、固定写 A、固定写 B、交替写、按公开优先级写），每家族从同一预热
起点各走若干条完整流，汇报预热准确率、流末质量、旧损伤、逐步曲线，并按锁定规则选出步长。
rules：在给定步长下比较固定与公开历史规则（含“写较弱一项”规则），用于 E1 判停后收尾。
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3m_core as C  # noqa: E402

LRS = (0.02, 0.05, 0.1)
KAPPA, MIN_WARM, MIN_GAIN = 0.05, 0.70, 0.02


def pol_keep(t, fam, acts, fbs):
    return C.K


def pol_A(t, fam, acts, fbs):
    return C.A


def pol_B(t, fam, acts, fbs):
    return C.B


def pol_alt(t, fam, acts, fbs):
    return C.A if t % 2 == 1 else C.B


def pol_prio(t, fam, acts, fbs):
    """按公开优先级写：确定性低差异排程，使前 t 步中写 A 的份额最接近 p。"""
    return C.A if np.floor(t * fam.p + 0.5) > np.floor((t - 1) * fam.p + 0.5) else C.B


def pol_weaker(t, fam, acts, fbs):
    """写较弱一项：用最近一条已到期反馈的执行后两任务准确率，写 p·(1-acc_A) 与 (1-p)·(1-acc_B) 较大者；
    尚无到期反馈时交替写。"""
    due = [s for s in fbs if s + 3 <= t]
    if not due:
        return pol_alt(t, fam, acts, fbs)
    f = fbs[max(due)]
    return C.A if fam.p * (1 - f[2]) >= (1 - fam.p) * (1 - f[3]) else C.B


POLICIES = dict(keep=pol_keep, A=pol_A, B=pol_B, alt=pol_alt, prio=pol_prio, weaker=pol_weaker)
ACCEPT_POLICIES = ('keep', 'A', 'B', 'alt', 'prio')


def run_stream(fam, th_w, lr, variant, policy, stream):
    pan = C.make_panels(fam, stream, th_w)
    th, n_w, acts, fbs, curve = th_w, 0, {}, {}, []
    for t in range(1, C.T + 1):
        a = POLICIES[policy](t, fam, acts, fbs)
        new = th
        if a != C.K:
            X, y = C.stream_batch(fam, stream, t, a)
            new = C.write(th, a, X, y, lr, C.order_bit(fam, stream, t), variant)
            n_w += 1
        fbs[t], acts[t] = C.feedback(fam, stream, t, th, new), a
        th = C.from_bytes(C.to_bytes(new))                    # 每次写完从保存的参数重开
        ev = C.evaluate(th, pan)
        curve.append([ev['q_A'], ev['q_B'], ev['d_A'], ev['d_B']])
    ev = C.evaluate(th, pan)
    return dict(**ev, n_writes=n_w, J={str(l): C.utility(ev, fam.p, n_w, l) for l in (0.0, 0.001, 0.002)},
                actions=''.join(C.NAMES[acts[t]] for t in range(1, C.T + 1)), curve=curve)


def run_family(args):
    split, fid, n_streams, lrs, policies, variant = args
    fam = C.make_family(split, fid)
    out = dict(fid=fid, p=fam.p, cos=fam.cos, start_pos=fam.start_pos, by_lr={})
    for lr in lrs:
        th_w = C.warmup(fam, lr, variant)
        warm = []
        for s in range(n_streams):
            pan = C.make_panels(fam, 2000 + s, th_w)
            warm.append([C.accuracy(th_w, pan.dx[t], pan.dy[t], t) for t in (C.A, C.B)] +
                        [C.accuracy(th_w, pan.qx[t], pan.qy[t], t) for t in (C.A, C.B)])
        res = {pol: [run_stream(fam, th_w, lr, variant, pol, 2000 + s) for s in range(n_streams)]
               for pol in policies}
        out['by_lr'][str(lr)] = dict(warm=np.mean(warm, 0).tolist(), streams=res)
    return out


def summarize(fams, lr: str, policies) -> dict:
    """先在家族内对流取平均，再对家族等权。"""
    pf = {}
    for pol in policies:
        rows = []
        for fm in fams:
            st = fm['by_lr'][lr]['streams'][pol]
            rows.append([np.mean([s[k] for s in st]) for k in ('q_A', 'q_B', 'd_A', 'd_B')] +
                        [np.mean([s['J']['0.001'] for s in st])])
        rows = np.array(rows)
        pf[pol] = dict(zip(('q_A', 'q_B', 'd_A', 'd_B', 'J'), rows.mean(0).tolist()))
        pf[pol]['J_sd_family'] = float(rows[:, 4].std(ddof=1)) if len(rows) > 1 else None
        curves = np.array([[s['curve'] for s in fm['by_lr'][lr]['streams'][pol]] for fm in fams])
        pf[pol]['curve_mean'] = curves.mean((0, 1)).round(5).tolist()
    warm = np.array([fm['by_lr'][lr]['warm'] for fm in fams]).mean(0).tolist()
    return dict(warm_acc_warmdist=warm[:2], warm_acc_enddist=warm[2:], policies=pf)


def criteria(sm: dict) -> dict:
    pf = sm['policies']
    c1 = all(x >= MIN_WARM for x in sm['warm_acc_warmdist'])
    gA = pf['A']['q_A'] - pf['keep']['q_A']
    gB = pf['B']['q_B'] - pf['keep']['q_B']
    c2 = gA >= MIN_GAIN and gB >= MIN_GAIN
    holders = [p for p in ('A', 'B', 'alt', 'prio') if pf[p]['d_A'] <= KAPPA and pf[p]['d_B'] <= KAPPA]
    return dict(warm_ok=c1, gain_A=gA, gain_B=gB, gain_ok=c2, damage_holders=holders, damage_ok=bool(holders),
                passed=bool(c1 and c2 and holders), alt_J=pf['alt']['J'])


def select_lr(by_lr: dict) -> dict:
    """PLAN.md §2.2：在三项验收都通过的步长中取交替写 π0 的平均 J_T（λ=0.001）最大者；差值小于 1e-4 视为平手，
    平手优先 0.05。都不通过则返回 None 并列出失败条件。"""
    ok = {lr: c for lr, c in by_lr.items() if c['passed']}
    if not ok:
        return dict(selected=None, reason='no step size passes', failed={lr: c for lr, c in by_lr.items()})
    best = max(ok.values(), key=lambda c: c['alt_J'])['alt_J']
    ties = [lr for lr, c in ok.items() if best - c['alt_J'] < 1e-4]
    sel = '0.05' if '0.05' in ties else max(ties, key=lambda lr: ok[lr]['alt_J'])
    return dict(selected=float(sel), passing=sorted(ok), ties=ties)


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = C.SPLIT[a.split]
    lo, hi = map(int, a.families.split(':'))
    lrs = LRS if a.lr is None else (a.lr,)
    pols = ACCEPT_POLICIES if a.cmd == 'run' else tuple(POLICIES)
    jobs = [(split, f, a.streams, lrs, pols, a.variant) for f in range(lo, hi)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        fams = sorted(ex.map(run_family, jobs), key=lambda r: r['fid'])
    with open(out / 'families.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for r in fams:
            f.write(json.dumps(r) + '\n')
    res = dict(split=a.split, families=a.families, streams=a.streams, variant=a.variant, cmd=a.cmd,
               seconds=round(time.time() - t0, 1), by_lr={})
    for lr in lrs:
        sm = summarize(fams, str(lr), pols)
        sm['criteria'] = criteria(sm)
        res['by_lr'][str(lr)] = sm
    if a.cmd == 'run':
        res['selection'] = select_lr({lr: v['criteria'] for lr, v in res['by_lr'].items()})
    (out / 'summary.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                      newline='\n')
    for lr, v in res['by_lr'].items():
        print('lr', lr, 'warm', np.round(v['warm_acc_warmdist'], 4), 'crit', {k: (round(x, 4) if isinstance(x, float)
              else x) for k, x in v['criteria'].items()})
        for pol, m in v['policies'].items():
            print('   ', pol.ljust(6), {k: round(m[k], 4) for k in ('q_A', 'q_B', 'd_A', 'd_B', 'J')})
    if 'selection' in res:
        print('selection:', res['selection'])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'rules'):
        r = sub.add_parser(name)
        r.add_argument('--split', required=True, choices=sorted(C.SPLIT))
        r.add_argument('--families', required=True)
        r.add_argument('--streams', type=int, default=4)
        r.add_argument('--lr', type=float, default=None)
        r.add_argument('--variant', default='order', choices=('order', 'one'))
        r.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
        r.add_argument('--out', required=True)
    cmd_run(ap.parse_args())


if __name__ == '__main__':
    main()
