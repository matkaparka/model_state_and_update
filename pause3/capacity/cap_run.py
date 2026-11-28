"""限容量知识写入：首批开发的运行器（RUN_PLAN.md 第 2–4 节）。

  python cap_run.py run --out runs/cap_dev1 --prefixes dev-00:dev-07

环境变量：CAP_MODEL（底座目录）、CAP_ROLES（角色清单目录，默认 data/roles）、CAP_DEVICE（默认 cuda；CPU 冒烟用 cpu）、
CAP_SCREEN_MAX（只给 CPU 冒烟用：保护题最多筛多少道）、CAP_SMALL（只给 CPU 冒烟用：中心语料与探针各取前 N 条）。
每个前缀写一份 prefix_<name>.json.gz，已存在的前缀跳过（可续跑）。官方确认组不加载。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2EXP = HERE.parents[1] / 'pause2' / 'experiments'
for d in ('self_observation_008', 'reversal_pilot_009', 'key_thresholds_010', 'editor_compare_011',
          'field_prefix_ablation_012'):
    if str(P2EXP / d) not in sys.path:
        sys.path.insert(0, str(P2EXP / d))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import cap_core as C  # noqa: E402
from cap_data import read_gz, sha, write_gz  # noqa: E402
from fp_core import FPEditor, FPGen, Row  # noqa: E402
from fp_data import Q_PREFIX, token_at  # noqa: E402
from rv_editor import EditWritable, Fact, LocalCfg  # noqa: E402
from so_data import h, norm  # noqa: E402
from so_model import fmt_prompt  # noqa: E402

FP12_CONFIG = P2EXP / 'field_prefix_ablation_012' / 'config_dev.json'
N_PROTECT = 128
ACTIONS = ('KEEP', 'A', 'B')
CODE_FILES = [HERE / n for n in ('cap_core.py', 'cap_data.py', 'cap_run.py', 'RUN_PLAN.md', 'PLAN.md')] + [
    P2EXP / p for p in ('field_prefix_ablation_012/fp_core.py', 'field_prefix_ablation_012/fp_data.py',
                        'field_prefix_ablation_012/config_dev.json', 'key_thresholds_010/kt_core.py',
                        'reversal_pilot_009/rv_editor.py', 'reversal_pilot_009/rv_policy.py',
                        'editor_compare_011/ec_eval.py', 'editor_compare_011/ec_data.py',
                        'self_observation_008/so_data.py', 'self_observation_008/so_model.py',
                        'self_observation_008/so_policy.py')]


def seed_of(*parts) -> int:
    return h('cap1-seed', *parts) % (2 ** 31 - 1)


def lf_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def set_determinism():
    """As Pause3's earlier rounds (eager attention is chosen at load time), but a nondeterministic op only warns: the
    bitwise checks of RUN_PLAN §4 report whether every write and answer reproduced."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- environment --------------------------------------------------------------------------------------------------
class Env:
    def __init__(self, model_path, roles_dir, device='cuda', small: int | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        set_determinism()
        self.cfg = json.loads(FP12_CONFIG.read_text(encoding='utf-8'))
        self.device = device
        pub = read_gz(Path(roles_dir) / 'public.json.gz')
        self.pub_sha = pub['sha']
        self.ctx = pub['context']
        probes, corpus = pub['probes'], pub['corpus']
        if small:
            probes, corpus = probes[:small], corpus[:small]
        self.roles = read_gz(Path(roles_dir) / 'roles_dev.json.gz')['prefixes']
        self.tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, attn_implementation='eager',
                                                     dtype=getattr(torch, self.cfg.get('dtype', 'bfloat16'))).to(device)
        n_layers = model.config.num_hidden_layers
        sites = [s.format(i=i) for i in range(n_layers) for s in self.cfg['sites']]
        self.wm = EditWritable(model, self.tok, sites, rank=int(self.cfg['rank']), scale=float(self.cfg['scale']),
                               clip=self.cfg.get('clip'))
        local = dict(self.cfg['local'])
        local['layers'] = tuple(local['layers'])
        self.editor = FPEditor(LocalCfg(**local))
        t0 = time.time()
        self.prep = self.editor.prepare(self.wm, corpus)
        self.probe_info = self.editor.set_probes(self.wm, probes, self.ctx)
        sync()
        self.prep_seconds = time.time() - t0
        ev = self.cfg['eval']
        self.gen = FPGen(self.wm, self.editor, ev['widths'], ev['batch'], ev['max_new'])
        self.ctx_ids = self.tok.encode(self.ctx, add_special_tokens=False)
        self.nctx = len(self.ctx_ids)
        self.block = tuple(range(self.nctx))           # FP-12 'off': no residual on the format examples
        self.d = int(model.get_output_embeddings().weight.shape[1])
        self._ids = {}

    def ids(self, q: str) -> list[int]:
        if q not in self._ids:
            ids = self.tok.encode(fmt_prompt(q, self.ctx), add_special_tokens=False)
            if ids[:self.nctx] != self.ctx_ids:
                raise RuntimeError('the format context does not tokenise as a prefix of the prompt')
            self._ids[q] = ids
        return self._ids[q]

    def plain(self):
        self.wm.extra = {}


# ---- evaluation -----------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(env: Env, table, questions: list[str]):
    """Fixed-shape greedy answers. table None: the plain base; otherwise the table's routing tensors (possibly with no
    rows) and its thresholds; FP-12 'off' blocking. Returns GenOut list and the route order (phys per entry)."""
    rows = [Row(env.ids(q), env.nctx, 0, env.block) for q in questions]
    order = []
    if table is None:
        env.plain()
        thr = torch.zeros((1, 0), device=env.device)
    else:
        K, V, T, order = table.route()
        env.wm.extra = {'route_k': K, 'route_v': V}
        thr = T.unsqueeze(0)
    try:
        outs = env.gen.run(rows, thr)
    finally:
        env.plain()
    return outs, order


def fact_items(facts: dict, uids: list[str]) -> list[tuple]:
    out = []
    for u in uids:
        f = facts[u]
        out.append((u, 'r', f['rephrase']))
        if f['persona']:
            out.append((u, 'p', f['persona']))
    return out


def run_eval(env: Env, table, facts: dict, fact_uids: list[str], prot: list[dict], reverse=False):
    """One blind evaluation: the facts' rephrase/persona questions and the protection questions."""
    items = fact_items(facts, fact_uids) + [('prot', str(i), c['question']) for i, c in enumerate(prot)]
    qs = [q for _, _, q in items]
    if reverse:
        qs = qs[::-1]
    sync()
    t0 = time.time()
    outs, order = generate(env, table, qs)
    sync()
    secs = time.time() - t0
    if reverse:
        outs = outs[::-1]
    ok, texts, fired = [], [], []
    for (u, kind, q), o in zip(items, outs):
        valid = set(facts[u]['valid']) if u != 'prot' else {norm(prot[int(kind)]['answer'])}
        ok.append('1' if norm(o.text) in valid else '0')
        texts.append(o.text)
        ents = sorted({e for e, _ in o.fired})
        fired.append([table.meta[order[e]].uid for e in ents] if order else [])
    return dict(ok=''.join(ok), texts=texts, fired=fired, seconds=secs, n=len(items))


# ---- readouts R ------------------------------------------------------------------------------------------------------
@torch.no_grad()
def readout(env: Env, table, probes: list[dict], batch: int = 32):
    """Teacher-forced pass on the table (None: routing off). Per probe: mean log-prob of ' <answer>', whether an entry
    fired at the anchor token, and that entry's residual norm (0 if none)."""
    tok, wm, ed = env.tok, env.wm, env.editor
    seqs = []
    for pr in probes:
        text = fmt_prompt(pr['question'], env.ctx)
        p = tok.encode(text, add_special_tokens=False)
        t = tok.encode(' ' + pr['answer'].strip(), add_special_tokens=False)
        char = len(env.ctx) + len(Q_PREFIX) + pr['span'][1] - 1
        seqs.append((p, t, token_at(tok, text, char)))
    route = table.route() if table is not None else None
    out = []
    sync()
    t0 = time.time()
    for s in range(0, len(seqs), batch):
        part = seqs[s:s + batch]
        width = max(len(p) + len(t) for p, t, _ in part)
        x = torch.full((len(part), width), wm.pad, dtype=torch.long)
        mask = torch.zeros((len(part), width), dtype=torch.long)
        blk = torch.zeros((len(part), width), dtype=torch.bool)
        for r, (p, t, _) in enumerate(part):
            x[r, :len(p) + len(t)] = torch.tensor(p + t)
            mask[r, :len(p) + len(t)] = 1
            blk[r, :env.nctx] = True
        x, mask = x.to(env.device), mask.to(env.device)
        if route is not None and route[0].shape[0]:
            K, V, T, order = route
            wm.extra = {'route_k': K, 'route_v': V, 'route_t': T, 'route_block': blk.to(env.device)}
        else:
            wm.extra = {}
        ed.log, ed._fwd = [], 0
        try:
            hid = wm._decoder()(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        finally:
            log, ed.log = ed.log, None
            env.plain()
        head = wm.model.get_output_embeddings()
        at = {}
        for fwd, _, rows, pos, ents in (log or []):
            if fwd == 0:
                for r, p_, e in zip(rows, pos, ents):
                    at[(r, p_)] = e
        for r, (p, t, a) in enumerate(part):
            pos = torch.arange(len(p) - 1, len(p) - 1 + len(t), device=env.device)
            tt = torch.tensor(t, device=env.device)
            lp = torch.log_softmax(head(hid[r, pos]).float(), -1)
            val = float(lp[torch.arange(len(t), device=env.device), tt].mean())
            e = at.get((r, a))
            if e is not None:
                K, V, T, order = route
                out.append(dict(lp=val, fired=1, norm=float(V[e].norm()), entry=table.meta[order[e]].uid))
            else:
                out.append(dict(lp=val, fired=0, norm=0.0, entry=None))
    sync()
    return out, time.time() - t0


def summarise_R(per_probe: dict, groups: dict) -> dict:
    """24 numbers: for each of the four groups and each measure, mean and minimum."""
    res = {}
    for gname, uids in groups.items():
        for m in ('lp', 'fired', 'norm'):
            vals = [per_probe[u][m] for u in uids]
            res[f'{gname}.{m}.mean'] = sum(vals) / len(vals)
            res[f'{gname}.{m}.min'] = min(vals)
    return res


# ---- compiling -------------------------------------------------------------------------------------------------------
def compile_batch(env: Env, facts: list[dict], seed: int):
    ed, wm = env.editor, env.wm
    for f in facts:
        ed.anchors[(f['question'], f['span_text'])] = tuple(f['span'])
    fl = [Fact(f['question'], f['answer'], f['span_text']) for f in facts]
    env.plain()
    sync()
    t0 = time.time()
    rec = ed.edit(wm, fl, env.ctx, seed)
    sync()
    secs = time.time() - t0
    K, V, T = wm.extra['route_k'], wm.extra['route_v'], wm.extra['route_t']
    env.plain()
    if K.shape[0] != len(facts):
        raise RuntimeError(f'{K.shape[0]} entries for {len(facts)} facts')
    entries = {f['uid']: (K[i].clone(), V[i].clone(), float(T[i])) for i, f in enumerate(facts)}
    keep = {k: rec.get(k) for k in ('n', 'subject_found', 'z_loss_mean', 'z_nll_mean', 'z_nll_max', 'z_converged',
                                    'delta_rel_mean', 'raised_thresholds', 'threshold_mean')}
    keep.update(seconds=secs, seed=seed, templates=ed.random_prefixes(wm, seed))
    return entries, keep


def entries_equal(a: dict, b: dict):
    same, diff = True, 0.0
    for u in a:
        for x, y in zip(a[u][:2], b[u][:2]):
            same &= bool(torch.equal(x, y))
            diff = max(diff, float((x - y).abs().max()))
        same &= a[u][2] == b[u][2]
        diff = max(diff, abs(a[u][2] - b[u][2]))
    return same, diff


def items_of(facts: dict, uids: list[str]) -> list[C.Item]:
    return [C.Item(u, (facts[u]['subject_id'], facts[u]['relation_id']), norm(facts[u]['answer']), facts[u]['group'])
            for u in uids]


def check_64(t: C.SlotTable):
    K, V, T, order = t.route()
    if t.n_live() != C.CAP or K.shape[0] != C.CAP or V.shape[0] != C.CAP or T.shape[0] != C.CAP:
        raise RuntimeError(f'table holds {t.n_live()} logical slots and {K.shape[0]} routing rows, not 64')


def plan_rows(plan) -> list:
    return [[p.uid, p.kind, p.phys, p.evicted, p.seq] for p in plan]


def canon_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                          .encode('utf-8')).hexdigest()


# ---- one prefix ------------------------------------------------------------------------------------------------------
def run_prefix(env: Env, name: str, checks_all_branches: bool, log=print) -> dict:
    P = env.roles[name]
    facts = P['facts']
    dev = env.device
    clock = dict(compile=[], install=[], snapshot=[], reload=[], eval=[], readout=[])
    checks = {}
    t_start = time.time()

    # 1. protection questions: base answers in the pool order until 128 are right
    cands = P['protection']
    limit = int(os.environ.get('CAP_SCREEN_MAX') or len(cands))
    chosen, base_texts, n_checked, s = [], [], 0, 0
    t0 = time.time()
    while len(chosen) < N_PROTECT and s < min(limit, len(cands)):
        part = cands[s:min(s + 512, limit)]
        outs, _ = generate(env, None, [c['question'] for c in part])
        for c, o in zip(part, outs):
            n_checked += 1
            if norm(o.text) == norm(c['answer']):
                chosen.append(c)
                base_texts.append(o.text)
                if len(chosen) == N_PROTECT:
                    break
        s += len(part)
    prot = chosen
    clock['screen'] = time.time() - t0
    # empty table = base, on the first 64 candidates
    first = [c['question'] for c in cands[:64]]
    o_plain, _ = generate(env, None, first)
    o_empty, _ = generate(env, C.SlotTable(env.d, dev), first)
    checks['empty_table_equals_base'] = all(a.text == b.text for a, b in zip(o_plain, o_empty))

    # 2. twin preloads (two pre-registered compile seeds), event batches compiled once
    pre_uids = P['preload']
    pre_items = items_of(facts, pre_uids)
    seeds = dict(preload=[seed_of(name, 'preload', k) for k in (0, 1)], event1=seed_of(name, 'event1'),
                 event2=[seed_of(name, 'event2', j) for j in range(len(P['futures']))])
    pre, compiles = {}, {}
    for k in (0, 1):
        ent, rec = compile_batch(env, [facts[u] for u in pre_uids], seeds['preload'][k])
        clock['compile'].append(['preload', k, len(pre_uids), rec['seconds']])
        t0 = time.time()
        t, plan = C.SlotTable(env.d, dev).install(pre_items, ent)
        clock['install'].append(['preload', time.time() - t0])
        check_64(t)
        pre[k] = t
        compiles[f'preload{k}'] = rec
    first_A, first_B = P['first']['A'], P['first']['B']
    ent_first, recs_first = {}, {}
    for lab, uids in (('A', first_A), ('B', first_B)):
        ent_first[lab], recs_first[lab] = compile_batch(env, [facts[u] for u in uids], seeds['event1'])
        clock['compile'].append(['event1', lab, len(uids), recs_first[lab]['seconds']])
    ent_fut, recs_fut = [], []
    for j, fu in enumerate(P['futures']):
        e, r = compile_batch(env, [facts[u] for u in fu['A']], seeds['event2'][j])
        ent_fut.append(e)
        recs_fut.append(r)
        clock['compile'].append(['event2', j, len(fu['A']), r['seconds']])
    # compile reproducibility: event-1 batch A again
    again, r_again = compile_batch(env, [facts[u] for u in first_A], seeds['event1'])
    clock['compile'].append(['check_event1', 'A', len(first_A), r_again['seconds']])
    same, diff = entries_equal(ent_first['A'], again)
    checks['compile_reproducible'] = dict(bitwise=same, max_abs_diff=diff)
    tw = dict(digest=[pre[k].digest() for k in (0, 1)],
              templates=[compiles[f'preload{k}']['templates'] for k in (0, 1)])
    tw['identical'] = tw['digest'][0] == tw['digest'][1]

    # public catalog and the two eviction lists (identical in both states)
    plans = {lab: pre[0].plan(items_of(facts, uids)) for lab, uids in (('A', first_A), ('B', first_B))}
    evict = {lab: [p.evicted for p in plans[lab] if p.evicted] for lab in plans}
    public = {}
    for k in (0, 1):
        pk = {lab: plan_rows(pre[k].plan(items_of(facts, uids))) for lab, uids in (('A', first_A), ('B', first_B))}
        H = dict(config=sha(FP12_CONFIG), public=env.pub_sha, seeds=seeds, preload=pre_uids, first=P['first'],
                 texts={u: [facts[u]['question'], facts[u]['answer']] for u in pre_uids + first_A + first_B})
        D = dict(catalog=pre[k].catalog(), next_seq=pre[k].next_seq, plans=pk)
        public[k] = dict(H=canon_hash(H), D=canon_hash(D))
    checks['public_history_identical'] = public[0] == public[1]

    # 3. per state: readouts, immediate and end-of-stream evaluations
    initial = pre_uids
    offered1 = first_A + first_B
    groups = dict(candA=first_A, evictA=evict['A'], candB=first_B, evictB=evict['B'])
    probe_uids = sorted(set(first_A + first_B + evict['A'] + evict['B']))
    probes = [dict(uid=u, question=facts[u]['question'], answer=facts[u]['answer'], span=facts[u]['span'])
              for u in probe_uids]
    states = {}
    for k in (0, 1):
        st = dict(branches={})
        r_cur, secs = readout(env, pre[k], probes)
        r_base, secs_b = readout(env, None, probes)
        clock['readout'].append([k, len(probes), secs, secs_b])
        per = {u: r for u, r in zip(probe_uids, r_cur)}
        st['R'] = summarise_R(per, groups)
        st['R_probes'] = {u: per[u] for u in probe_uids}
        st['base_lp'] = {u: r['lp'] for u, r in zip(probe_uids, r_base)}
        for a in ACTIONS:
            br = {}
            t0 = time.time()
            if a == 'KEEP':
                t1, plan = pre[k], []
            else:
                t1, plan = pre[k].install(items_of(facts, first_A if a == 'A' else first_B), ent_first[a])
            clock['install'].append([f'event1_{a}', time.time() - t0])
            check_64(t1)
            t0 = time.time()
            snap1 = t1.to_bytes()
            clock['snapshot'].append([f'event1_{a}', time.time() - t0, len(snap1)])
            t0 = time.time()
            t1r = C.SlotTable.from_bytes(snap1, dev)
            clock['reload'].append([f'event1_{a}', time.time() - t0])
            br['digest1'] = hashlib.sha256(snap1).hexdigest()
            br['plan'] = plan_rows(plan)
            if t1r.digest() != br['digest1']:
                raise RuntimeError('snapshot round trip changed the table')
            ev = run_eval(env, t1r, facts, initial + offered1, prot)
            clock['eval'].append([f'immediate_{a}', ev['n'], ev['seconds']])
            br['immediate'] = ev
            if a == 'KEEP':
                br['keep_bytes_equal_preload'] = snap1 == pre[k].to_bytes()
                ev2 = run_eval(env, C.SlotTable.from_bytes(snap1, dev), facts, initial + offered1, prot, reverse=True)
                clock['eval'].append(['immediate_KEEP_reversed', ev2['n'], ev2['seconds']])
                br['keep_rerun_identical'] = ev2['texts'] == ev['texts']
            br['futures'] = []
            for j, fu in enumerate(P['futures']):
                t0 = time.time()
                t2, plan2 = t1r.install(items_of(facts, fu['A']), ent_fut[j])
                clock['install'].append([f'event2_{a}_{j}', time.time() - t0])
                check_64(t2)
                snap2 = t2.to_bytes()
                t2r = C.SlotTable.from_bytes(snap2, dev)
                ev = run_eval(env, t2r, facts, initial + offered1 + fu['drawn'], prot)
                clock['eval'].append([f'end_{a}_{j}', ev['n'], ev['seconds']])
                br['futures'].append(dict(j=j, digest2=hashlib.sha256(snap2).hexdigest(), plan=plan_rows(plan2),
                                          end=ev))
            st['branches'][a] = br
            # reload and reproduce the next write: recompile A_0 from scratch on the reloaded snapshot
            if checks_all_branches or (k == 1 and a == 'B'):
                t_re = C.SlotTable.from_bytes(snap1, dev)
                fu = P['futures'][0]
                e0, r0 = compile_batch(env, [facts[u] for u in fu['A']], seeds['event2'][0])
                clock['compile'].append(['check_event2', f'{k}{a}', len(fu['A']), r0['seconds']])
                t2c, _ = t_re.install(items_of(facts, fu['A']), e0)
                same_e, diff_e = entries_equal(ent_fut[0], e0)
                ev_c = run_eval(env, C.SlotTable.from_bytes(t2c.to_bytes(), dev), facts,
                                initial + offered1 + fu['drawn'], prot)
                clock['eval'].append([f'check_end_{k}{a}', ev_c['n'], ev_c['seconds']])
                checks.setdefault('reload_reproduces_next_write', []).append(dict(
                    state=k, action=a, digest_equal=t2c.digest() == br['futures'][0]['digest2'],
                    entries_bitwise=same_e, max_abs_diff=diff_e, eval_identical=ev_c['texts'] == br['futures'][0]['end']['texts']))
            log(f'{name} state {k} action {a} done ({time.time() - t_start:.0f} s)', flush=True)
        states[str(k)] = st
    checks['keep'] = {k: dict(bytes_equal=states[k]['branches']['KEEP']['keep_bytes_equal_preload'],
                              rerun_identical=states[k]['branches']['KEEP']['keep_rerun_identical']) for k in states}
    rec = dict(
        prefix=name, seeds=seeds, twin=tw, public_hashes=public, compiles=compiles, compiles_first=recs_first,
        compiles_future=recs_fut, preload=pre_uids, first=P['first'], futures=P['futures'],
        catalog=pre[0].catalog(), evict=evict, evict_overlap=len(set(evict['A']) & set(evict['B'])),
        protection=dict(n=len(prot), checked=n_checked, pool=len(cands), questions=[c['question'] for c in prot],
                        answers=[c['answer'] for c in prot], base_texts=base_texts),
        items=dict(immediate=fact_items(facts, initial + offered1),
                   end=[fact_items(facts, initial + offered1 + fu['drawn']) for fu in P['futures']]),
        states=states, checks=checks, clock=clock, seconds=time.time() - t_start,
        tensor_bytes=pre[0].tensor_bytes())
    return rec


# ---- command -----------------------------------------------------------------------------------------------------------
def parse_prefixes(spec: str) -> list[str]:
    a, b = spec.split(':')
    role, i = a.split('-')
    _, j = b.split('-')
    return [f'{role}-{x:02d}' for x in range(int(i), int(j) + 1)]


def cmd_run(out: Path, prefixes: list[str], log=print):
    out.mkdir(parents=True, exist_ok=True)
    model = os.environ.get('CAP_MODEL') or 'E:/research/pause2/models/qwen3_0.6b_base'
    roles = Path(os.environ.get('CAP_ROLES') or HERE / 'data' / 'roles')
    device = os.environ.get('CAP_DEVICE') or 'cuda'
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('no CUDA device')
    small = int(os.environ['CAP_SMALL']) if os.environ.get('CAP_SMALL') else None
    t0 = time.time()
    env = Env(model, roles, device, small)
    info = dict(started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), prefixes=prefixes, device=device,
                gpu=torch.cuda.get_device_name() if device == 'cuda' else None, torch=torch.__version__,
                model=str(model), roles_manifest_sha=sha(roles / 'manifest.json'),
                roles_files={n: sha(roles / n) for n in ('public.json.gz', 'roles_dev.json.gz')},
                code={p.name if p.parent == HERE else str(p.relative_to(P2EXP)).replace(os.sep, '/'): lf_sha(p)
                      for p in CODE_FILES if p.exists()},
                run_plan_sha16=lf_sha(HERE / 'RUN_PLAN.md')[:16], prep=env.prep, probes=env.probe_info,
                prep_seconds=env.prep_seconds, load_seconds=time.time() - t0, nctx=env.nctx, d=env.d,
                small=small, screen_max=os.environ.get('CAP_SCREEN_MAX'))
    run_json = out / 'run.json'
    if not run_json.exists():
        run_json.write_text(json.dumps(info, indent=1, default=str) + '\n', encoding='utf-8', newline='\n')
    else:
        (out / f'run_resume_{int(time.time())}.json').write_text(json.dumps(info, indent=1, default=str) + '\n',
                                                                 encoding='utf-8', newline='\n')
    for i, name in enumerate(prefixes):
        path = out / f'prefix_{name}.json.gz'
        if path.exists():
            log(f'{name}: exists, skipped', flush=True)
            continue
        if torch.cuda.is_available() and device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        rec = run_prefix(env, name, checks_all_branches=(i == 0), log=log)
        if device == 'cuda':
            rec['peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated())
        tmp = out / f'prefix_{name}.json.gz.tmp'
        write_gz(tmp, rec)
        tmp.replace(path)
        c = rec['checks']
        log(f'{name} written: {rec["seconds"]:.0f} s; protection {rec["protection"]["n"]}/{rec["protection"]["checked"]}; '
            f'empty=base {c["empty_table_equals_base"]}; compile bitwise {c["compile_reproducible"]["bitwise"]}; '
            f'public same {c["public_history_identical"]}; keep {c["keep"]}; '
            f'reload {[(x["digest_equal"], x["eval_identical"]) for x in c["reload_reproduces_next_write"]]}',
            flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('run',))
    ap.add_argument('--out', required=True)
    ap.add_argument('--prefixes', default='dev-00:dev-07')
    a = ap.parse_args(argv)
    cmd_run(Path(a.out), parse_prefixes(a.prefixes))


if __name__ == '__main__':
    main()
