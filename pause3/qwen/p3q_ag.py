"""Pause3 第三轮｜BoolQ × AG News 任务资格的开发筛查（AG_ELIG_PLAN.md，运行前冻结）。

  python p3q_ag.py run --out runs/ag_elig [--prefixes 0:8]        GPU（vast.ai）
  python p3q_ag.py analyze runs/ag_elig [--boot 2000]            笔记本 CPU，只读主机返回的逐题 logit

同一零适配器出发走 64 个时隙：奇数是 BoolQ 时隙，偶数是 AG News 时隙。四组：全程保持、只写 BoolQ、只写 AG News、
交替写。各组在同一任务的对应时隙共用同一批题与小批顺序。
- BoolQ 沿用 v1 的写入与 yes/no 读出。
- AG News 每题列出四个类别。写入时每题取一种轮换排列，每个小批的正确字母 A–D 各两次。评估时每题按四种轮换排列
  各读一次 “ A”–“ D” 的 logit，按类别取平均后取最大者为预测（字母位置的偏好在平均中正好抵消）。
环境变量：P3Q_MODEL、P3Q_ROLES（v1 清单，只用 BoolQ）、P3Q_ROLES_AG（AG News 清单）、P3Q_DEVICE。官方盲测与确认组
（预留给独立复核）都不加载。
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
import p3q_diag as DG  # noqa: E402
import p3q_stream as S  # noqa: E402
from p3q_ag_data import LETTER_IDS, TASK as AGT, render  # noqa: E402
from p3q_data import u01  # noqa: E402
from p3q_stream import A, B, K  # noqa: E402

SLOTS = 64
CKPTS = (0, 16, 32, 48, 64)
SC = 5                    # 本轮开发筛查的阶段码（v1 用过 1–4 与 9）
SC_RESERVED = 6           # 预留给独立复核的前缀，本轮不用
ARMS = ('onlyA', 'onlyB', 'alt')          # 有写入的三组；全程保持就是零适配器本身
N_PER_CLASS = dict(q=500, d=500, fb=500)
AG_BATCH = 64
GAIN, KAPPA = 0.02, 0.05
PLAN = HERE / 'AG_ELIG_PLAN.md'
TASKS2 = ('boolq', AGT)
SETS = ('q', 'd', 'fb')


def plan_sha16() -> str:
    return hashlib.sha256(PLAN.read_bytes().replace(b'\r\n', b'\n')).hexdigest()[:16]


def file_sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


# ---- 时隙 ------------------------------------------------------------------------------------------------------
def slot_task(s: int) -> int:
    return A if s % 2 == 1 else B


def arm_action(arm: str, s: int) -> int:
    task = slot_task(s)
    return dict(keep=K, onlyA=A if task == A else K, onlyB=B if task == B else K, alt=task)[arm]


# ---- AG News 数据池与面板 ---------------------------------------------------------------------------------------
class AGPools:
    def __init__(self, roles_dir: Path, stage: str, tokenizer, n_per_class: dict | None = None):
        assert stage in ('dev', 'confirm'), stage
        n_per_class = n_per_class or N_PER_CLASS
        self.tok = tokenizer
        self.manifest_sha = file_sha_lf(Path(roles_dir) / 'manifest.json')
        rows = []
        for line in (Path(roles_dir) / f'{AGT}_items.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['stage'] == stage:                         # 盲测与另一阶段都不加载
                rows.append(r)
        by = {}
        for r in rows:
            by.setdefault((r['role'], r['sub']), []).append(r)
        for v in by.values():
            v.sort(key=lambda r: r['id'])
        self.write_pool = by[('write', None)]
        sub = (lambda h: h) if stage == 'dev' else (lambda h: f'E1_{h}')
        self.sets = dict(q=self.select(by[('eval', sub('quality'))], 'q', n_per_class['q']),
                         d=self.select(by[('eval', sub('old'))], 'd', n_per_class['d']),
                         fb=self.select(by[('feedback', None)], 'fb', n_per_class['fb']))
        self.encode([it for v in self.sets.values() for it in v])

    @staticmethod
    def select(pool, tag: str, n: int):
        out = []
        for c in range(4):
            cls = sorted((r for r in pool if r['label'] == c), key=lambda r: u01('p3q-ag-panel', tag, r['id']))
            assert len(cls) >= n, (tag, c, len(cls))
            out += cls[:n]
        return sorted(out, key=lambda r: r['id'])

    def encode(self, items):
        todo = [it for it in items if 'ids_r' not in it]
        if not todo:
            return
        enc = self.tok.encode_batch([render(it['text'], r) for it in todo for r in range(4)], add_special_tokens=False)
        for n, it in enumerate(todo):
            it['ids_r'] = [enc[4 * n + r].ids for r in range(4)]

    def write_batch(self, stage_code: int, prefix: int, stream: int, step: int):
        """两个 8 题小批：每类各 2 题，16 题组 ID 互不相同；每个小批的正确字母 A–D 各两次，排列由此确定。"""
        g = S.rng(S.PURPOSE['write'], stage_code, prefix, stream, step, B)
        out, used = {c: [] for c in range(4)}, set()
        for i in g.permutation(len(self.write_pool)):
            r = self.write_pool[i]
            if len(out[r['label']]) < 4 and r['group'] not in used:
                out[r['label']].append(r)
                used.add(r['group'])
            if all(len(v) == 4 for v in out.values()):
                break
        assert all(len(v) == 4 for v in out.values()), 'write pool too small'
        mbs = []
        for j in range(2):
            mb = [x for c in range(4) for x in out[c][2 * j:2 * j + 2]]
            letters = g.permutation(np.repeat(np.arange(4), 2))
            self.encode(mb)
            items = []
            for k in g.permutation(8):
                it, L = mb[k], int(letters[k])
                r = (it['label'] - L) % 4
                items.append(dict(id=it['id'], group=it['group'], label=it['label'], arrangement=r, target=L,
                                  ids=it['ids_r'][r]))
            mbs.append(items)
        return mbs


class MCPanel:
    """每题四种排列各一条序列；按长度排序后固定切块，所有分支的张量形状相同。logits 返回 (题, 排列, 字母)。"""

    def __init__(self, items, device, batch: int = AG_BATCH):
        import p3q_model as M
        self.items = items
        self.labels = np.array([it['label'] for it in items], dtype=np.int8)
        seqs = [(i, r) for i in range(len(items)) for r in range(4)]
        order = sorted(range(len(seqs)), key=lambda k: (-len(items[seqs[k][0]]['ids_r'][seqs[k][1]]),
                                                        items[seqs[k][0]]['id'], seqs[k][1]))
        self.chunks = []
        for k in range(0, len(order), batch):
            pos = [seqs[x] for x in order[k:k + batch]]
            self.chunks.append((pos, M.pad_batch([items[i]['ids_r'][r] for i, r in pos], device)))

    def logits(self, model, ad, st) -> np.ndarray:
        import torch
        import p3q_model as M
        out = np.zeros((len(self.items), 4, 4), dtype=np.float32)
        with torch.no_grad():
            M.load_state(ad, st)
            for pos, (ids, att, last) in self.chunks:
                z = M.cand_logits(model, M.last_hidden(model, ids, att, last), LETTER_IDS).cpu().numpy()
                for (i, r), row in zip(pos, z):
                    out[i, r] = row
        return out


class AGCtx:
    def __init__(self):
        import torch
        from tokenizers import Tokenizer
        import p3q_model as M
        M.set_determinism()
        self.device = os.environ.get('P3Q_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.ad = M.load_model(os.environ['P3Q_MODEL'], self.device)
        tok = Tokenizer.from_file(str(Path(os.environ['P3Q_MODEL']) / 'tokenizer.json'))
        self.bq = S.Pools(Path(os.environ['P3Q_ROLES']), 'dev', tok)
        self.ag = AGPools(Path(os.environ['P3Q_ROLES_AG']), 'dev', tok)


def eval_sets(ctx):
    import p3q_model as M
    bq = ctx.bq
    return dict(boolq=dict(q=M.Panel(bq.eval_q['boolq'], ctx.device), d=M.Panel(bq.eval_d['boolq'], ctx.device),
                           fb=M.Panel(bq.by_role[('boolq', 'feedback', None)], ctx.device)),
                agnews={k: MCPanel(ctx.ag.sets[k], ctx.device) for k in SETS})


def draw(ctx, prefix: int, s: int, task: int):
    bit = S.order_bit(SC, prefix, 0, s)
    if task == A:
        mbs = ctx.bq.write_batch(A, SC, prefix, 0, s)
        return mbs, bit, DG.ids_sha(mbs)
    mbs = ctx.ag.write_batch(SC, prefix, 0, s)
    return mbs, bit, S.sha(json.dumps([[[x['id'], x['arrangement']] for x in mb] for mb in mbs]).encode())[:16]


def do_write(ctx, st, task: int, mbs, bit: int):
    import p3q_model as M
    if task == A:
        return M.write(ctx.model, ctx.ad, st, S.as_minibatches(mbs), bit)
    return M.write(ctx.model, ctx.ad, st, [([x['ids'] for x in mb], [x['target'] for x in mb]) for mb in mbs], bit,
                   cand=LETTER_IDS)


def run(ctx, out: Path, lo: int, hi: int):
    import torch
    import p3q_model as M
    out.mkdir(parents=True, exist_ok=True)
    sets = eval_sets(ctx)
    meta = dict(plan_sha16=plan_sha16(), stage='dev', stage_code=SC, slots=SLOTS, checkpoints=list(CKPTS),
                prefixes=[lo, hi], arms=list(ARMS), boolq_manifest_sha=ctx.bq.manifest_sha,
                agnews_manifest_sha=ctx.ag.manifest_sha, torch=torch.__version__,
                device=torch.cuda.get_device_name() if ctx.device == 'cuda' else 'cpu',
                sets={t: {k: [[r['id'], r['group'], r['label']] for r in sets[t][k].items] for k in SETS}
                      for t in TASKS2})
    DG.jdump(out / 'meta.json', meta)

    def evaluate(st, keys=('q', 'd')):
        res = {f'boolq_{k}': sets['boolq'][k].margins(ctx.model, ctx.ad, st) for k in keys}
        res.update({f'{AGT}_{k}': sets[AGT][k].logits(ctx.model, ctx.ad, st) for k in keys})
        return res

    if not (out / 'base.npz').exists():
        t0 = time.time()
        m0 = evaluate(M.AdState.init(ctx.ad, S.init_seed(SC, lo)), SETS)
        m1 = evaluate(M.AdState.init(ctx.ad, S.init_seed(SC, lo + 1)), SETS)
        same = all(np.array_equal(m0[k], m1[k]) for k in m0)
        DG.jdump(out / 'base.json', dict(zero_adapter_same_for_two_seeds=same, seconds=time.time() - t0))
        if not same:
            sys.exit('zero-adapter outputs differ between two V seeds')
        DG.save_npz(out / 'base.npz', m0)
        DG.log(f'zero adapter evaluated ({time.time() - t0:.0f} s); same for two seeds')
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
                    mbs, bit, h = draw(ctx, prefix, s, act)
                    st, info = do_write(ctx, st, act, mbs, bit)
                    writes.append(dict(slot=s, task=S.NAMES[act], bit=bit, ids=h, losses=info['losses'],
                                       grad_norms=info['grad_norms'], seconds=info['seconds'], tokens=info['tokens']))
                if s in CKPTS[1:]:
                    for k, v in evaluate(st).items():
                        arrays[f'{arm}_{s:02d}_{k}'] = v
                    ck[s] = dict(state_sha=st.digest(), adam_step=st.step, u_norm=float(st.U.norm()))
            rec['arms'][arm] = dict(n_writes=len(writes), writes=writes, checkpoints=ck)
        for arm, task in (('onlyA', 'A'), ('onlyB', 'B')):
            mine = {w['slot']: (w['ids'], w['bit']) for w in rec['arms'][arm]['writes']}
            alt = {w['slot']: (w['ids'], w['bit']) for w in rec['arms']['alt']['writes'] if w['task'] == task}
            assert mine == alt and len(mine) == SLOTS // 2, f'prefix {prefix}: {task} slots differ between arms'
        rec['shared_slots_identical'] = True
        rec['seconds'] = time.time() - t0
        DG.save_npz(out / f'prefix_{prefix}.npz', arrays)
        with open(rec_path, 'a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(rec) + '\n')
        yq, yb = sets['boolq']['q'].labels, sets[AGT]['q'].labels.astype(np.int64)
        qa = {arm: round(DG.ba(arrays[f'{arm}_{SLOTS}_boolq_q'], yq), 4) for arm in ARMS}
        qb = {arm: round(float(macro_recall(ag_correct(cat_scores(arrays[f'{arm}_{SLOTS}_{AGT}_q'])[None], yb), yb,
                                            np.ones(len(yb)), 4)[0]), 4) for arm in ARMS}
        DG.log(f'prefix {prefix} done in {time.time() - t0:.0f} s; slot {SLOTS} BoolQ q {qa}; AG News q {qb}')


def cmd_run(a):
    run(AGCtx(), Path(a.out), *map(int, a.prefixes.split(':')))


# ---- 指标（笔记本 CPU） ---------------------------------------------------------------------------------------------
_IDX = (np.arange(4)[None, :] - np.arange(4)[:, None]) % 4        # [r, c]：排列 r 中类别 c 所在的字母


def cat_scores(z: np.ndarray) -> np.ndarray:
    """z (..., 题, 排列, 字母) → (..., 题, 类别)：四种排列中各类别所在字母的 logit 平均。"""
    return np.take_along_axis(z, np.broadcast_to(_IDX, z.shape), axis=-1).mean(-2)


def ag_correct(s: np.ndarray, y: np.ndarray, bias=None) -> np.ndarray:
    """s (状态, 题, 类别)；相等时取下标最小的类别。"""
    z = s if bias is None else s + np.asarray(bias)[..., None, :]
    return np.argmax(z, axis=-1) == y[None]


def bq_correct(m: np.ndarray, y: np.ndarray, bias=None) -> np.ndarray:
    b = 0.0 if bias is None else np.asarray(bias)[..., None]
    return ((m + b) > 0) == (y[None] == 1)


def macro_recall(c: np.ndarray, y: np.ndarray, w: np.ndarray, ncls: int) -> np.ndarray:
    return np.mean([(c[:, y == k] * w[y == k]).sum(1) / w[y == k].sum() for k in range(ncls)], 0)


def damage(c: np.ndarray, ref: np.ndarray, w: np.ndarray) -> np.ndarray:
    return ((ref[None] & ~c) * w).sum(1) / (ref * w).sum()


def fit_bias_multi(s: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 60) -> np.ndarray:
    """类别等权的多项逻辑损失 Σ_c mean_{i∈c}[logsumexp(s_i+b) − s_ic − b_c] 下的类别偏置，b_0 = 0 定尺度（阻尼牛顿）。"""
    Kc = s.shape[1]
    a = np.zeros(len(y))
    for c in range(Kc):
        m = y == c
        a[m] = w[m] / w[m].sum()
    Y = np.eye(Kc)[y]

    def loss(b):
        z = s + b
        mx = z.max(1)
        return float((a * (mx + np.log(np.exp(z - mx[:, None]).sum(1)) - (z * Y).sum(1))).sum())

    b, cur = np.zeros(Kc), loss(np.zeros(Kc))
    for _ in range(iters):
        z = s + b
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = ((p - Y) * a[:, None]).sum(0)
        if np.abs(g).max() < 1e-12:
            break
        H = np.einsum('i,ij,jk->jk', a, p, np.eye(Kc)) - np.einsum('i,ij,ik->jk', a, p, p)
        step = np.zeros(Kc)
        step[1:] = np.linalg.solve(H[1:, 1:], g[1:])
        t = 1.0
        while t > 1e-8:
            nb = b - t * step
            nl = loss(nb)
            if nl <= cur:
                break
            t /= 2
        if nl > cur:
            break
        b, cur = nb, nl
    return b


class Data:
    def __init__(self, run: Path):
        self.meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
        self.recs = sorted([json.loads(x) for x in (run / 'prefixes.jsonl').read_text(encoding='utf-8').splitlines()
                            if x.strip()], key=lambda r: r['prefix'])
        self.prefixes = [r['prefix'] for r in self.recs]
        z = np.load(run / 'base.npz')
        self.base = {k: z[k] for k in z.files}
        arrs = [np.load(run / f'prefix_{p}.npz') for p in self.prefixes]
        self.st = {(arm, s): {k: np.stack([a[f'{arm}_{s:02d}_{k}'] for a in arrs])
                              for k in ('boolq_q', 'boolq_d', f'{AGT}_q', f'{AGT}_d')}
                   for arm in ARMS for s in CKPTS[1:]}
        self.y, self.g, self.ng = {}, {}, {}
        for t in TASKS2:
            for k in SETS:
                items = self.meta['sets'][t][k]
                groups = sorted({x[1] for x in items})
                gi = {gg: i for i, gg in enumerate(groups)}
                key = f'{t}_{k}'
                self.y[key] = np.array([x[2] for x in items], np.int64)
                self.g[key] = np.array([gi[x[1]] for x in items])
                self.ng[key] = len(groups)
        self.base_s = {k: cat_scores(self.base[f'{AGT}_{k}']) for k in SETS}
        self.ref = dict(boolq=bq_correct(self.base['boolq_d'][None], self.y['boolq_d'])[0],
                        agnews=ag_correct(self.base_s['d'][None], self.y[f'{AGT}_d'])[0])

    def ones(self):
        return {k: np.ones(len(v)) for k, v in self.y.items()}

    def draw(self, g):
        w = {}
        for k in self.y:
            cnt = np.bincount(g.integers(0, self.ng[k], self.ng[k]), minlength=self.ng[k])
            w[k] = cnt[self.g[k]].astype(float)
        return w


def base_stats(D: Data, w: dict) -> dict:
    """零适配器（全程保持）与它加上在反馈池上拟合的类别偏置后的 q、d。"""
    yq, yd, yf = D.y['boolq_q'], D.y['boolq_d'], D.y['boolq_fb']
    bA = DG.fit_bias(D.base['boolq_fb'][None].astype(np.float64), yf, w['boolq_fb'])
    out = dict(bias_A=float(bA[0]))
    for tag, bias in (('', None), ('_cal', bA)):
        out['q_A' + tag] = float(macro_recall(bq_correct(D.base['boolq_q'][None], yq, bias), yq, w['boolq_q'], 2)[0])
        out['d_A' + tag] = float(damage(bq_correct(D.base['boolq_d'][None], yd, bias), D.ref['boolq'], w['boolq_d'])[0])
    k = AGT
    bB = fit_bias_multi(D.base_s['fb'].astype(np.float64), D.y[f'{k}_fb'], w[f'{k}_fb'])
    out['bias_B'] = [float(x) for x in bB]
    for tag, bias in (('', None), ('_cal', bB)):
        out['q_B' + tag] = float(macro_recall(ag_correct(D.base_s['q'][None], D.y[f'{k}_q'], bias), D.y[f'{k}_q'],
                                              w[f'{k}_q'], 4)[0])
        out['d_B' + tag] = float(damage(ag_correct(D.base_s['d'][None], D.y[f'{k}_d'], bias), D.ref['agnews'],
                                        w[f'{k}_d'])[0])
    return out


def arm_correct(D: Data, arm: str, s: int) -> dict:
    st = D.st[(arm, s)]
    return dict(A_q=bq_correct(st['boolq_q'], D.y['boolq_q']), A_d=bq_correct(st['boolq_d'], D.y['boolq_d']),
                B_q=ag_correct(cat_scores(st[f'{AGT}_q']), D.y[f'{AGT}_q']),
                B_d=ag_correct(cat_scores(st[f'{AGT}_d']), D.y[f'{AGT}_d']))


def arm_stats(D: Data, C: dict, w: dict) -> dict:
    """每条前缀一个值。"""
    return dict(q_A=macro_recall(C['A_q'], D.y['boolq_q'], w['boolq_q'], 2),
                d_A=damage(C['A_d'], D.ref['boolq'], w['boolq_d']),
                q_B=macro_recall(C['B_q'], D.y[f'{AGT}_q'], w[f'{AGT}_q'], 4),
                d_B=damage(C['B_d'], D.ref['agnews'], w[f'{AGT}_d']))


def quantities(Pk: dict, Pa: dict) -> dict:
    q = dict(G_A=Pa['onlyA']['q_A'] - Pk['q_A'], G_B=Pa['onlyB']['q_B'] - Pk['q_B'],
             H_A=Pa['onlyA']['q_A'] - Pk['q_A_cal'], H_B=Pa['onlyB']['q_B'] - Pk['q_B_cal'],
             cal_gain_A=Pk['q_A_cal'] - Pk['q_A'], cal_gain_B=Pk['q_B_cal'] - Pk['q_B'],
             cal_d_A=Pk['d_A_cal'], cal_d_B=Pk['d_B_cal'],
             cross_B_by_onlyA=Pa['onlyA']['q_B'] - Pk['q_B'], cross_A_by_onlyB=Pa['onlyB']['q_A'] - Pk['q_A'],
             alt_gain_A=Pa['alt']['q_A'] - Pk['q_A'], alt_gain_B=Pa['alt']['q_B'] - Pk['q_B'])
    for arm in ARMS:
        q[f'd_A_{arm}'], q[f'd_B_{arm}'] = Pa[arm]['d_A'], Pa[arm]['d_B']
    return q


def v_ge(ci, thr):
    return 'PASS' if ci[0] >= thr else ('FAIL' if ci[1] < thr else 'UNDECIDED')


def v_le(ci, thr):
    return 'PASS' if ci[1] <= thr else ('FAIL' if ci[0] > thr else 'UNDECIDED')


def all_of(vs):
    return 'FAIL' if 'FAIL' in vs else ('PASS' if all(v == 'PASS' for v in vs) else 'UNDECIDED')


def any_of(vs):
    return 'PASS' if 'PASS' in vs else ('FAIL' if all(v == 'FAIL' for v in vs) else 'UNDECIDED')


def verdicts(ci: dict) -> dict:
    c1 = dict(A=v_ge(ci['G_A'], GAIN), B=v_ge(ci['G_B'], GAIN))
    pol = {arm: all_of([v_le(ci[f'd_A_{arm}'], KAPPA), v_le(ci[f'd_B_{arm}'], KAPPA)]) for arm in ARMS}
    c3 = dict(A=v_ge(ci['H_A'], GAIN), B=v_ge(ci['H_B'], GAIN))
    out = dict(C1_both_learn=all_of(list(c1.values())), C1_parts=c1,
               C2_some_policy_holds=any_of(list(pol.values())), C2_policies=pol,
               C3_beats_class_bias=all_of(list(c3.values())), C3_parts=c3)
    out['eligibility_dev_screen'] = all_of([out['C1_both_learn'], out['C2_some_policy_holds'],
                                            out['C3_beats_class_bias']])
    return out


def bootstrap(D: Data, n_boot: int, seed: int = 20261127) -> dict:
    g = np.random.default_rng(seed)
    P = len(D.prefixes)
    C = {arm: arm_correct(D, arm, SLOTS) for arm in ARMS}
    rows = []
    for _ in range(n_boot):
        w = D.draw(g)
        pf = g.integers(0, P, P)
        Pk = base_stats(D, w)
        Pa = {arm: {k: float(v[pf].mean()) for k, v in arm_stats(D, C[arm], w).items()} for arm in ARMS}
        rows.append(quantities(Pk, Pa))
    return {k: [float(np.quantile([r[k] for r in rows], 0.025)), float(np.quantile([r[k] for r in rows], 0.975))]
            for k in rows[0]}


def letter_diag(z: np.ndarray, y: np.ndarray) -> dict:
    """z (题, 排列, 字母)：逐排列所选字母的分布、逐排列准确率、四种排列选中同一类别的题所占比例。"""
    ch = z.argmax(-1)                                                # (题, 排列)
    cat = (ch + np.arange(4)[None, :]) % 4                           # 所选字母对应的类别
    return dict(letter_share=[float((ch == j).mean()) for j in range(4)],
                per_arrangement_acc=float((cat == y[:, None]).mean()),
                rotation_consistent=float((cat == cat[:, :1]).all(1).mean()))


def per_class(c: np.ndarray, y: np.ndarray) -> list:
    return [float(c[y == k].mean()) for k in range(4)]


def describe(D: Data) -> dict:
    w = D.ones()
    out = dict(keep=base_stats(D, w))
    yq, yaq = D.y['boolq_q'], D.y[f'{AGT}_q']
    out['keep']['B_per_class_recall'] = per_class(ag_correct(D.base_s['q'][None], yaq)[0], yaq)
    out['keep']['B_letters'] = letter_diag(D.base[f'{AGT}_q'], yaq)
    out['keep']['A_auroc_union'] = float(DG.auc_many(np.concatenate([D.base['boolq_q'], D.base['boolq_d']])[None],
                                                     np.concatenate([yq, D.y['boolq_d']]),
                                                     np.ones(len(yq) + len(D.y['boolq_d'])))[0])
    bin_ceiling = DG.fit_bias(D.base['boolq_q'][None].astype(np.float64), yq, np.ones(len(yq)))
    out['keep']['q_A_inpanel_cal'] = float(macro_recall(bq_correct(D.base['boolq_q'][None], yq, bin_ceiling), yq,
                                                        np.ones(len(yq)), 2)[0])
    bm = fit_bias_multi(D.base_s['q'].astype(np.float64), yaq, np.ones(len(yaq)))
    out['keep']['q_B_inpanel_cal'] = float(macro_recall(ag_correct(D.base_s['q'][None], yaq, bm), yaq,
                                                        np.ones(len(yaq)), 4)[0])
    curves = {}
    for arm in ARMS:
        curves[arm] = {}
        for s in CKPTS[1:]:
            st = arm_stats(D, arm_correct(D, arm, s), w)
            curves[arm][s] = {k: float(v.mean()) for k, v in st.items()}
        C = arm_correct(D, arm, SLOTS)
        st = arm_stats(D, C, w)
        zq = D.st[(arm, SLOTS)][f'{AGT}_q']
        curves[arm]['per_prefix_64'] = {k: [float(x) for x in v] for k, v in st.items()}
        curves[arm]['B_per_class_recall_64'] = [float(np.mean([per_class(C['B_q'][i], yaq)[k] for i in range(len(zq))]))
                                                for k in range(4)]
        L = [letter_diag(zq[i], yaq) for i in range(len(zq))]
        curves[arm]['B_letters_64'] = dict(letter_share=[float(np.mean([x['letter_share'][j] for x in L]))
                                                         for j in range(4)],
                                           per_arrangement_acc=float(np.mean([x['per_arrangement_acc'] for x in L])),
                                           rotation_consistent=float(np.mean([x['rotation_consistent'] for x in L])))
        mu = np.concatenate([D.st[(arm, SLOTS)]['boolq_q'], D.st[(arm, SLOTS)]['boolq_d']], 1)
        curves[arm]['A_auroc_union_64'] = float(DG.auc_many(mu, np.concatenate([yq, D.y['boolq_d']]),
                                                            np.ones(mu.shape[1])).mean())
    out['curves'] = curves
    losses = {}
    for arm in ARMS:
        for task in ('A', 'B'):
            L = [[np.mean(x['losses']) for x in r['arms'][arm]['writes'] if x['task'] == task] for r in D.recs]
            if L and L[0]:
                L = np.array(L)
                losses[f'{arm}_{task}'] = dict(first4=float(L[:, :4].mean()), last4=float(L[:, -4:].mean()))
    out['write_losses'] = losses
    return out


def consistency(D: Data, diag_base: Path) -> dict:
    out = dict(shared_slots_identical=all(r['shared_slots_identical'] for r in D.recs),
               adam_steps={arm: sorted({r['arms'][arm]['checkpoints'][str(SLOTS)]['adam_step'] for r in D.recs})
                           for arm in ARMS})
    if diag_base.exists():
        z = np.load(diag_base)
        out['boolq_base_equals_round2'] = {k: bool(np.array_equal(z[f'boolq_{k}'], D.base[f'boolq_{k}'])) for k in SETS}
    return out


def cmd_analyze(a):
    run = Path(a.run)
    D = Data(run)
    assert D.meta['plan_sha16'] == plan_sha16(), 'plan changed after the run'
    w = D.ones()
    Pk = base_stats(D, w)
    Pa = {arm: {k: float(v.mean()) for k, v in arm_stats(D, arm_correct(D, arm, SLOTS), w).items()} for arm in ARMS}
    q = quantities(Pk, Pa)
    ci = bootstrap(D, a.boot)
    ver = verdicts(ci)
    out = dict(plan_sha16=D.meta['plan_sha16'], device=D.meta['device'], n_prefixes=len(D.prefixes),
               prefixes=D.prefixes, point=q, ci95=ci, verdicts=ver, describe=describe(D),
               consistency=consistency(D, Path(a.diag_base)),
               seconds_per_prefix=float(np.mean([r['seconds'] for r in D.recs])))
    DG.jdump(run / 'analysis.json', out)
    print(json.dumps({k: round(v, 4) for k, v in q.items()}, indent=1))
    print(json.dumps({k: [round(x, 4) for x in v] for k, v in ci.items()}))
    print('verdicts:', json.dumps(ver))
    print('consistency:', json.dumps(out['consistency']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--prefixes', default='0:8')
    z = sub.add_parser('analyze')
    z.add_argument('run')
    z.add_argument('--boot', type=int, default=2000)
    z.add_argument('--diag-base', default=str(HERE / 'runs' / 'diag_wic' / 'base.npz'))
    a = ap.parse_args()
    dict(run=cmd_run, analyze=cmd_analyze)[a.cmd](a)


if __name__ == '__main__':
    main()
