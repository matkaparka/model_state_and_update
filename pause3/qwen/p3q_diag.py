"""Pause3 Qwen｜WiC 三臂配对诊断（DIAG_WIC_PLAN.md，运行前冻结）。

  python p3q_diag.py run --out runs/diag_wic [--prefixes 100:116]        GPU（vast.ai）
  python p3q_diag.py analyze runs/diag_wic [--boot 2000]                 笔记本 CPU，只读主机返回的逐题 logit 差

同一零适配器出发走 64 个时隙：奇数是 BoolQ 时隙，偶数是 WiC 时隙。第 1–40 隙用资格阶段预热的抽样与随机位，第 41–64 隙
用其正式流第 1–24 步的。三臂：① 全程保持；② WiC 时隙写 WiC、BoolQ 时隙保持；③ WiC 时隙写 WiC、BoolQ 时隙写 BoolQ。
第 0、8、…、64 隙保存两任务 q/d 面板与反馈池的逐题 logit(yes)−logit(no)。环境变量同 p3q_run.py；官方盲测不加载。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3q_stream as S  # noqa: E402
from p3q_stream import A, B, K, TASKS  # noqa: E402

SLOTS, WARMUP = 64, 40
CKPTS = tuple(range(0, SLOTS + 1, 8))
SC = S.STAGE_CODE['eligibility']
SETS = ('q', 'd', 'fb')
ARMS = ('wic_only', 'alt')                       # ② 与 ③；① 是零适配器本身
GAIN, KAPPA, AUC_TOL, GAP = 0.02, 0.05, 0.02, 0.10
PLAN = HERE / 'DIAG_WIC_PLAN.md'
TN = {'boolq': 'A', 'wic': 'B'}


def plan_sha16() -> str:
    return hashlib.sha256(PLAN.read_bytes().replace(b'\r\n', b'\n')).hexdigest()[:16]


def jdump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')


def log(msg: str):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), msg, flush=True)


# ---- 时隙 ------------------------------------------------------------------------------------------------------
def slot_task(s: int) -> int:
    return A if s % 2 == 1 else B


def slot_draw(pools, prefix: int, s: int, task: int):
    """第 s 隙（1..64）该任务的公开批与执行器随机位，键与资格阶段预热（s ≤ 40）和正式流（s > 40）相同。"""
    if s <= WARMUP:
        i = s - 1
        return pools.write_batch(task, SC, prefix, 0, i, warm=True), S.order_bit(SC, prefix, 0, -1 - i)
    t = s - WARMUP
    return pools.write_batch(task, SC, prefix, 0, t), S.order_bit(SC, prefix, 0, t)


def arm_action(arm: str, s: int) -> int:
    task = slot_task(s)
    if arm == 'keep':
        return K
    if arm == 'wic_only':
        return B if task == B else K
    if arm == 'alt':
        return task
    raise ValueError(arm)


def ids_sha(mbs) -> str:
    return S.sha(json.dumps([[r['id'] for r in mb] for mb in mbs]).encode())[:16]


def save_npz(path: Path, arrays: dict):
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---- 运行（GPU） --------------------------------------------------------------------------------------------------
def eval_sets(ctx):
    import p3q_model as M
    return {t: dict(q=ctx.panels[t][0], d=ctx.panels[t][1],
                    fb=M.Panel(ctx.pools.by_role[(t, 'feedback', None)], ctx.device)) for t in TASKS}


def run(ctx, out: Path, lo: int, hi: int):
    import torch
    import p3q_model as M
    out.mkdir(parents=True, exist_ok=True)
    sets = eval_sets(ctx)
    meta = dict(plan_sha16=plan_sha16(), stage='dev', stage_code=SC, slots=SLOTS, warmup_slots=WARMUP,
                checkpoints=list(CKPTS), prefixes=[lo, hi], arms=list(ARMS), manifest_sha=ctx.pools.manifest_sha,
                items_sha=ctx.pools.items_sha, torch=torch.__version__,
                device=torch.cuda.get_device_name() if ctx.device == 'cuda' else 'cpu',
                sets={t: {k: [[r['id'], r['group'], r['label']] for r in sets[t][k].items] for k in SETS}
                      for t in TASKS})
    jdump(out / 'meta.json', meta)

    def margins(st):
        return {f'{t}_{k}': sets[t][k].margins(ctx.model, ctx.ad, st) for t in TASKS for k in SETS}

    if not (out / 'base.npz').exists():
        t0 = time.time()
        m0 = margins(M.AdState.init(ctx.ad, S.init_seed(SC, lo)))
        m1 = margins(M.AdState.init(ctx.ad, S.init_seed(SC, lo + 1)))
        same = all(np.array_equal(m0[k], m1[k]) for k in m0)
        jdump(out / 'base.json', dict(zero_adapter_same_for_two_seeds=same, seconds=time.time() - t0,
                                      q={t: M.balanced_accuracy((m0[f'{t}_q'] > 0) == (sets[t]['q'].labels == 1),
                                                                sets[t]['q'].labels) for t in TASKS}))
        if not same:
            sys.exit('zero-adapter margins differ between two V seeds')
        save_npz(out / 'base.npz', m0)
        log(f'① zero adapter evaluated ({time.time() - t0:.0f} s); same for two seeds')
    rec_path = out / 'prefixes.jsonl'
    done = set()
    if rec_path.exists():
        done = {json.loads(x)['prefix'] for x in rec_path.read_text(encoding='utf-8').splitlines() if x.strip()}
    for prefix in range(lo, hi):
        if prefix in done:
            continue
        t0 = time.time()
        seed = S.init_seed(SC, prefix)
        st0 = M.AdState.init(ctx.ad, seed)
        arrays, rec = {}, dict(prefix=prefix, seed=seed, arms={})
        for arm in ARMS:
            st, writes, ck = st0, [], {0: dict(state_sha=st0.digest(), adam_step=0, u_norm=0.0)}
            for s in range(1, SLOTS + 1):
                act = arm_action(arm, s)
                if act != K:
                    mbs, bit = slot_draw(ctx.pools, prefix, s, act)
                    st, info = ctx.write(st, mbs, bit)
                    writes.append(dict(slot=s, task=S.NAMES[act], bit=bit, ids=ids_sha(mbs), losses=info['losses'],
                                       grad_norms=info['grad_norms'], seconds=info['seconds'], tokens=info['tokens']))
                if s in CKPTS:
                    for k, v in margins(st).items():
                        arrays[f'{arm}_{s:02d}_{k}'] = v
                    ck[s] = dict(state_sha=st.digest(), adam_step=st.step, u_norm=float(st.U.norm()))
            rec['arms'][arm] = dict(n_writes=len(writes), writes=writes, checkpoints=ck)
        wa = {w['slot']: (w['ids'], w['bit']) for w in rec['arms']['alt']['writes'] if w['task'] == 'B'}
        wb = {w['slot']: (w['ids'], w['bit']) for w in rec['arms']['wic_only']['writes']}
        assert wa == wb and len(wb) == SLOTS // 2, f'prefix {prefix}: WiC slots differ between arms'
        rec['wic_slots_identical'] = True
        rec['seconds'] = time.time() - t0
        save_npz(out / f'prefix_{prefix}.npz', arrays)
        with open(rec_path, 'a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(rec) + '\n')
        qs = {arm: round(ba(arrays[f'{arm}_{SLOTS}_wic_q'], sets['wic']['q'].labels), 4) for arm in ARMS}
        log(f'prefix {prefix} done in {time.time() - t0:.0f} s; WiC q at slot {SLOTS}: {qs}')


def cmd_run(a):
    import p3q_run as R
    run(R.Ctx('dev'), Path(a.out), *map(int, a.prefixes.split(':')))


# ---- 指标（笔记本 CPU） ---------------------------------------------------------------------------------------------
def ba(m: np.ndarray, y: np.ndarray) -> float:
    """与 p3q_model.balanced_accuracy 相同的算法（复现核对需要逐位相同）。"""
    c = (m > 0) == (y == 1)
    return float((c[y == 1].mean() + c[y == 0].mean()) / 2)


def expit(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def fit_bias(Mm: np.ndarray, y: np.ndarray, w: np.ndarray, lo=-40.0, hi=40.0, iters=48) -> np.ndarray:
    """每行一个标量 b：两类等权逻辑损失 mean_yes softplus(−(m+b)) + mean_no softplus(m+b) 的最小点（导数单调，二分）。"""
    wp = np.where(y == 1, w, 0.0)
    wn = np.where(y == 0, w, 0.0)
    wp, wn = wp / wp.sum(), wn / wn.sum()
    a = np.full(Mm.shape[0], lo)
    b = np.full(Mm.shape[0], hi)
    for _ in range(iters):
        c = (a + b) / 2
        z = Mm + c[:, None]
        g = -(expit(-z) * wp).sum(1) + (expit(z) * wn).sum(1)
        neg = g < 0
        a, b = np.where(neg, c, a), np.where(neg, b, c)
    return (a + b) / 2


def recalls(Mm, y, w, bias):
    pred = (Mm + bias[:, None]) > 0
    pos, neg = y == 1, y == 0
    ry = (pred[:, pos] * w[pos]).sum(1) / w[pos].sum()
    rn = ((~pred[:, neg]) * w[neg]).sum(1) / w[neg].sum()
    return ry, rn


def pairwise(m, y) -> np.ndarray:
    mp, mn = m[y == 1], m[y == 0]
    return (mp[:, None] > mn[None, :]).astype(np.float32) + np.float32(0.5) * (mp[:, None] == mn[None, :])


def auc_many(Mm, y, w) -> np.ndarray:
    wp, wn = w[y == 1], w[y == 0]
    return np.array([float(wp @ pairwise(m, y) @ wn) for m in Mm]) / (wp.sum() * wn.sum())


def best_threshold_ba(m, y) -> float:
    """面板自身最优阈值下的平衡准确率（只作描述）。"""
    cut = np.concatenate([[-np.inf], np.sort(m)])
    pos, neg = y == 1, y == 0
    best = 0.0
    for c in cut:
        p = m > c
        best = max(best, (p[pos].mean() + (~p[neg]).mean()) / 2)
    return float(best)


class Data:
    def __init__(self, run: Path):
        self.meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
        self.recs = sorted([json.loads(x) for x in (run / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()
                            if x.strip()], key=lambda r: r['prefix'])
        self.prefixes = [r['prefix'] for r in self.recs]
        z = np.load(run / 'base.npz')
        self.base = {k: z[k] for k in z.files}
        arrs = [np.load(run / f'prefix_{p}.npz') for p in self.prefixes]
        n = len(arrs)
        self.st = {}
        for arm in ARMS:
            for s in CKPTS:
                self.st[(arm, s)] = ({k: np.repeat(v[None], n, 0) for k, v in self.base.items()} if s == 0 else
                                     {k: np.stack([a[f'{arm}_{s:02d}_{k}'] for a in arrs]) for k in self.base})
        self.y, self.g, self.ng = {}, {}, {}
        for t in TASKS:
            for k in SETS:
                items = self.meta['sets'][t][k]
                groups = sorted({x[1] for x in items})
                gi = {gg: i for i, gg in enumerate(groups)}
                key = f'{t}_{k}'
                self.y[key] = np.array([x[2] for x in items], np.int8)
                self.g[key] = np.array([gi[x[1]] for x in items])
                self.ng[key] = len(groups)
                assert len(self.base[key]) == len(items)

    def ones(self):
        return {k: np.ones(len(v)) for k, v in self.y.items()}

    def draw(self, g: np.random.Generator):
        w = {}
        for k in self.y:
            cnt = np.bincount(g.integers(0, self.ng[k], self.ng[k]), minlength=self.ng[k])
            w[k] = cnt[self.g[k]].astype(float)
        return w


def task_stats(D: Data, t: str, mm: dict, w: dict, auc: bool = True) -> dict:
    """mm：该任务三个集合的 (状态数, 题数) logit 差；w：题权重。返回每个状态一个数的字典。"""
    yq, yd, yf = D.y[f'{t}_q'], D.y[f'{t}_d'], D.y[f'{t}_fb']
    wq, wd, wf = w[f'{t}_q'], w[f'{t}_d'], w[f'{t}_fb']
    Mq, Md, Mf = mm['q'], mm['d'], mm['fb']
    Mu, yu, wu = np.concatenate([Mq, Md], 1), np.concatenate([yq, yd]), np.concatenate([wq, wd])
    ref = (D.base[f'{t}_d'] > 0) == (yd == 1)                     # 第 0 隙（零适配器）答对的旧题
    b = fit_bias(Mf, yf, wf)
    out = dict(b=b)
    for tag, bias in (('', np.zeros(len(b))), ('_cal', b)):
        ry, rn = recalls(Mq, yq, wq, bias)
        out['q' + tag], out['ry_q' + tag], out['rn_q' + tag] = (ry + rn) / 2, ry, rn
        ryu, rnu = recalls(Mu, yu, wu, bias)
        out['ry_u' + tag], out['rn_u' + tag], out['gap_u' + tag] = ryu, rnu, ryu - rnu
        now = ((Md + bias[:, None]) > 0) == (yd == 1)
        out['d' + tag] = ((ref & ~now) * wd).sum(1) / (ref * wd).sum()
        out['d_num' + tag] = (ref & ~now).sum(1)
    out['d_den'] = np.full(len(b), int(ref.sum()))
    out['acc'] = (((Mq > 0) == (yq == 1)) * wq).sum(1) / wq.sum()
    out['yes_rate_u'] = ((Mu > 0) * wu).sum(1) / wu.sum()
    bu = np.concatenate([D.base[f'{t}_q'], D.base[f'{t}_d']])
    out['shift_u'] = ((Mu - bu[None]) * wu).sum(1) / wu.sum()
    if auc:
        out['auc_q'] = auc_many(Mq, yq, wq)
        out['auc_d'] = auc_many(Md, yd, wd)
        out['auc_u'] = auc_many(Mu, yu, wu)
    return out


def state_block(D: Data, arm: str, s: int, t: str) -> dict:
    if arm == 'keep':
        return {k: D.base[f'{t}_{k}'][None] for k in SETS}
    return {k: D.st[(arm, s)][f'{t}_{k}'] for k in SETS}


def point_estimates(D: Data) -> dict:
    """每个检查点、每臂、每任务：16 条前缀的平均与逐前缀值。"""
    w = D.ones()
    res = {'keep': {t: {k: float(v[0]) for k, v in task_stats(D, t, state_block(D, 'keep', 0, t), w).items()}
                    for t in TASKS}}
    for t in TASKS:
        res['keep'][t]['best_threshold_q'] = best_threshold_ba(D.base[f'{t}_q'], D.y[f'{t}_q'])
    for arm in ARMS:
        res[arm] = {}
        for s in CKPTS:
            res[arm][s] = {}
            for t in TASKS:
                st = task_stats(D, t, state_block(D, arm, s, t), w)
                res[arm][s][t] = dict(mean={k: float(np.mean(v)) for k, v in st.items()},
                                      per_prefix={k: [float(x) for x in v] for k, v in st.items()})
            if s == SLOTS:
                res[arm][s]['best_threshold_q'] = {
                    t: float(np.mean([best_threshold_ba(m, D.y[f'{t}_q']) for m in D.st[(arm, s)][f'{t}_q']]))
                    for t in TASKS}
    return res


def window_damage(D: Data, arm: str, t: str, s0: int = WARMUP, s1: int = SLOTS) -> dict:
    """资格阶段口径：以本臂第 s0 隙答对的 d 面板题为分母，量到第 s1 隙被改错的比例。"""
    yd = D.y[f'{t}_d']
    ref = (D.st[(arm, s0)][f'{t}_d'] > 0) == (yd == 1)
    now = (D.st[(arm, s1)][f'{t}_d'] > 0) == (yd == 1)
    d = (ref & ~now).sum(1) / np.maximum(ref.sum(1), 1)
    return dict(mean=float(d.mean()), per_prefix=[float(x) for x in d])


def quantities(Pk: dict, Pa: dict) -> dict:
    """第 64 隙的判定量。Pk：① 每任务一个值；Pa[arm][t]：各臂（已对前缀取平均）。"""
    kB, kA = Pk['wic'], Pk['boolq']
    q = dict(keep_cal_gain_B=kB['q_cal'] - kB['q'], keep_gap_B=kB['gap_u'], keep_auc_B=kB['auc_u'],
             keep_d_B_cal=kB['d_cal'], keep_d_A_cal=kA['d_cal'], keep_cal_gain_A=kA['q_cal'] - kA['q'])
    for arm in ARMS:
        aB, aA = Pa[arm]['wic'], Pa[arm]['boolq']
        q.update({f'{arm}_gain_B': aB['q'] - kB['q'], f'{arm}_gain_A': aA['q'] - kA['q'],
                  f'{arm}_d_A': aA['d'], f'{arm}_d_B': aB['d'], f'{arm}_dauc_B': aB['auc_u'] - kB['auc_u'],
                  f'{arm}_gap_B': aB['gap_u'], f'{arm}_gain_B_cal': aB['q_cal'] - kB['q_cal'],
                  f'{arm}_d_B_cal': aB['d_cal'], f'{arm}_d_A_cal': aA['d_cal']})
    aw, al = Pa['wic_only']['wic'], Pa['alt']['wic']
    q.update(alt_minus_wic_only_q_B=al['q'] - aw['q'], alt_minus_wic_only_d_B=al['d'] - aw['d'],
             alt_minus_wic_only_auc_B=al['auc_u'] - aw['auc_u'])
    return q


def decide(q: dict) -> dict:
    L = {arm: q[f'{arm}_gain_B'] >= GAIN for arm in ARMS}
    H = {arm: q[f'{arm}_d_A'] <= KAPPA and q[f'{arm}_d_B'] <= KAPPA for arm in ARMS}
    Lc = {arm: q[f'{arm}_gain_B_cal'] >= GAIN for arm in ARMS}
    R = {arm: abs(q[f'{arm}_dauc_B']) <= AUC_TOL for arm in ARMS}
    Y = {arm: q[f'{arm}_gap_B'] >= GAP for arm in ARMS}
    Y['keep'] = q['keep_gap_B'] >= GAP
    b1 = L['wic_only'] and H['wic_only'] and not (L['alt'] and H['alt'])
    b2 = {arm: (not (L[arm] and H[arm])) and R[arm] and Y[arm] for arm in ARMS}
    b2_gain_is_calibration = {arm: L[arm] and not Lc[arm] for arm in ARMS}
    b3 = (not L['wic_only']) and (not H['wic_only'])
    return dict(L=L, H=H, Lc=Lc, R=R, Y=Y, branch1_interference=b1, branch2_bias_not_ranking=b2,
                branch2_gain_is_calibration=b2_gain_is_calibration, branch3_end_combination=b3,
                other=not (b1 or b3))


THRESH = {**{f'{arm}_gain_B': GAIN for arm in ARMS}, **{f'{arm}_d_A': KAPPA for arm in ARMS},
          **{f'{arm}_d_B': KAPPA for arm in ARMS}, **{f'{arm}_gain_B_cal': GAIN for arm in ARMS},
          **{f'{arm}_gap_B': GAP for arm in ARMS}, 'keep_gap_B': GAP}


def bootstrap(D: Data, n_boot: int, seed: int = 20261126) -> dict:
    """前缀 × 题组两级自助（各臂各前缀共用同一组题权重；偏置每次在重抽权重上重拟合）。"""
    g = np.random.default_rng(seed)
    P = len(D.prefixes)
    blocks = {t: {k: np.concatenate([D.base[f'{t}_{k}'][None]] + [D.st[(arm, SLOTS)][f'{t}_{k}'] for arm in ARMS])
                  for k in SETS} for t in TASKS}
    yu = np.concatenate([D.y['wic_q'], D.y['wic_d']])
    Mu = np.concatenate([blocks['wic']['q'], blocks['wic']['d']], 1)
    C = np.stack([pairwise(m, yu) for m in Mu])                         # (1+2P, n_yes, n_no)
    pos, neg = yu == 1, yu == 0
    rows = []
    for _ in range(n_boot):
        w = D.draw(g)
        pf = g.integers(0, P, P)
        stats = {t: task_stats(D, t, blocks[t], w, auc=False) for t in TASKS}
        wu = np.concatenate([w['wic_q'], w['wic_d']])
        stats['wic']['auc_u'] = np.einsum('i,sij,j->s', wu[pos], C, wu[neg]) / (wu[pos].sum() * wu[neg].sum())
        Pk = {t: {k: float(v[0]) for k, v in stats[t].items()} for t in TASKS}
        Pa = {}
        for j, arm in enumerate(ARMS):
            sl = slice(1 + j * P, 1 + (j + 1) * P)
            Pa[arm] = {t: {k: float(v[sl][pf].mean()) for k, v in stats[t].items()} for t in TASKS}
        rows.append(quantities(Pk, Pa))
    keys = rows[0].keys()
    return {k: [float(np.quantile([r[k] for r in rows], 0.025)), float(np.quantile([r[k] for r in rows], 0.975))]
            for k in keys}


def reproduction_check(D: Data, elig_path: Path) -> dict:
    """③ 在资格阶段的前缀上：第 40 隙对预热末、第 64 隙（以第 40 隙为参照）对交替写的流末。"""
    if not elig_path.exists():
        return dict(available=False)
    recs = {r['prefix']: r for r in (json.loads(x) for x in elig_path.read_text(encoding='utf-8').splitlines()
                                      if x.strip())}
    out, diffs, exact, n = {}, [], 0, 0
    for i, p in enumerate(D.prefixes):
        if p not in recs:
            continue
        mine = {}
        for t in TASKS:
            nm = TN[t]
            yq, yd = D.y[f'{t}_q'], D.y[f'{t}_d']
            m40q, m64q = D.st[('alt', WARMUP)][f'{t}_q'][i], D.st[('alt', SLOTS)][f'{t}_q'][i]
            c40d = (D.st[('alt', WARMUP)][f'{t}_d'][i] > 0) == (yd == 1)
            c64d = (D.st[('alt', SLOTS)][f'{t}_d'][i] > 0) == (yd == 1)
            mine[('warm', f'q_{nm}')] = ba(m40q, yq)
            mine[('warm', f'acc_{nm}')] = float(((m40q > 0) == (yq == 1)).mean())
            mine[('warm', f'd_{nm}_den')] = int(c40d.sum())
            mine[('alt', f'q_{nm}')] = ba(m64q, yq)
            mine[('alt', f'acc_{nm}')] = float(((m64q > 0) == (yq == 1)).mean())
            num = int((c40d & ~c64d).sum())
            mine[('alt', f'd_{nm}_num')] = num
            mine[('alt', f'd_{nm}')] = num / max(int(c40d.sum()), 1)
        ref = recs[p]
        row = {}
        for (where, k), v in mine.items():
            theirs = ref['warm'][k] if where == 'warm' else ref['policies']['alt']['final'][k]
            row[f'{where}:{k}'] = [v, theirs]
            diffs.append(abs(v - theirs))
            exact += v == theirs
            n += 1
        out[str(p)] = row
    return dict(available=True, prefixes=sorted(out), n_values=n, exact_equal=int(exact),
                max_abs_diff=float(max(diffs)) if diffs else None, values=out)


def loss_curves(D: Data) -> dict:
    out = {}
    for arm, tasks in (('wic_only', ('B',)), ('alt', ('A', 'B'))):
        for task in tasks:
            L = np.array([[np.mean(w['losses']) for w in r['arms'][arm]['writes'] if w['task'] == task]
                          for r in D.recs])
            out[f'{arm}_{task}'] = dict(mean_by_write=[float(x) for x in L.mean(0)],
                                        first4=float(L[:, :4].mean()), last4=float(L[:, -4:].mean()))
    return out


def cmd_analyze(a):
    run = Path(a.run)
    D = Data(run)
    assert D.meta['plan_sha16'] == plan_sha16(), 'plan changed after the run'
    P = point_estimates(D)
    Pk = {t: P['keep'][t] for t in TASKS}
    Pa = {arm: {t: P[arm][SLOTS][t]['mean'] for t in TASKS} for arm in ARMS}
    q = quantities(Pk, Pa)
    dec = decide(q)
    ci = bootstrap(D, a.boot) if a.boot else {}
    near = {k: (ci[k][0] <= thr <= ci[k][1]) for k, thr in THRESH.items() if k in ci}
    curves = {arm: {s: {t: {k: P[arm][s][t]['mean'][k] for k in ('q', 'd', 'auc_u', 'gap_u', 'q_cal', 'd_cal', 'b',
                                                               'shift_u', 'yes_rate_u', 'acc')}
                        for t in TASKS} for s in CKPTS} for arm in ARMS}
    out = dict(plan_sha16=D.meta['plan_sha16'], device=D.meta['device'], n_prefixes=len(D.prefixes),
               prefixes=D.prefixes, wic_slots_identical=all(r['wic_slots_identical'] for r in D.recs),
               keep=P['keep'], quantities=q, ci95=ci, near_threshold=near, decision=dec,
               curves=curves, per_prefix_64={arm: {t: P[arm][SLOTS][t]['per_prefix'] for t in TASKS} for arm in ARMS},
               best_threshold_q_64={arm: P[arm][SLOTS]['best_threshold_q'] for arm in ARMS},
               window_damage_40_64={arm: {t: window_damage(D, arm, t) for t in TASKS} for arm in ARMS},
               loss_curves=loss_curves(D),
               adam_steps={arm: sorted({r['arms'][arm]['checkpoints'][str(SLOTS)]['adam_step'] for r in D.recs})
                           for arm in ARMS},
               reproduction=reproduction_check(D, Path(a.eligibility)),
               seconds={'per_prefix_mean': float(np.mean([r['seconds'] for r in D.recs]))})
    jdump(run / 'analysis.json', out)
    show = {k: round(v, 4) for k, v in q.items()}
    print(json.dumps(show, indent=1, ensure_ascii=False))
    if ci:
        print(json.dumps({k: [round(x, 4) for x in v] for k, v in ci.items()}, ensure_ascii=False))
    print('decision:', json.dumps(dec, ensure_ascii=False))
    print('near threshold:', [k for k, v in near.items() if v])
    rp = out['reproduction']
    if rp.get('available'):
        print(f"reproduction: {rp['exact_equal']}/{rp['n_values']} equal, max diff {rp['max_abs_diff']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--prefixes', default='100:116')
    z = sub.add_parser('analyze')
    z.add_argument('run')
    z.add_argument('--boot', type=int, default=2000)
    z.add_argument('--eligibility', default=str(HERE / 'runs' / 'eligibility' / 'prefixes.jsonl'))
    a = ap.parse_args()
    dict(run=cmd_run, analyze=cmd_analyze)[a.cmd](a)


if __name__ == '__main__':
    main()
