"""自然退化的局部修复回放（REPLAY_PLAN.md 第 2–4 节）。

  python rp_replay.py run --out runs/replay_001 [--streams D1,D2]

用 FP-12 的原代码与配置重建 D1、D2 的流末修正表（正/关格），与 FP-12 的记录逐位、逐题比对；目标题在 matched 下复现错答、在
统一 0.92 下复现答对，才往下做。随后只用目标的改写问法定位候选槽，每次只把一个候选槽的阈值改为 0.92，在同一组题上评测；另做
方案外的单槽关闭诊断和全表统一 0.92 对照。环境变量：RV_DATA_DIR、RV_MODEL_PATH（同 FP-12）；RP_RECORDS（FP-12 记录目录）；
只给 CPU 冒烟用的 RP_CAP（每批编辑上限）与 RP_SMOKE=1（不设复现门，目标不在流里时换一条代用）。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2EXP = HERE.parents[1] / 'pause2' / 'experiments'
FP12 = P2EXP / 'field_prefix_ablation_012'
for d in ('self_observation_008', 'reversal_pilot_009', 'key_thresholds_010', 'editor_compare_011',
          'field_prefix_ablation_012'):
    if str(P2EXP / d) not in sys.path:
        sys.path.insert(0, str(P2EXP / d))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

TARGETS = {'D1': '5:45882:1ffd2fb4cf19', 'D2': '3:33537:d9bb6417877e'}
CELL = 'corr/off'
T = 7
REPAIR_THR = 0.92
CODE = [HERE / n for n in ('rp_find.py', 'rp_replay.py', 'REPLAY_PLAN.md')]


def lf_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def write_gz(path: Path, obj):
    data = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    with open(path, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
        g.write(data)


def records_dir() -> Path:
    return Path(os.environ.get('RP_RECORDS') or FP12 / 'runs' / 'dev_001')


def load_record(name: str) -> dict:
    with gzip.open(records_dir() / f'stream_{name}.json.gz', 'rb') as g:
        return json.loads(g.read().decode('utf-8'))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- FP-12's encodings ----------------------------------------------------------------------------------------------
def codes(fired, own_entry, is_loc: bool) -> tuple[str, str]:
    """FP-12's per-item region bitmask and own-entry code (fp_run.run_stream, step 5)."""
    m = 0
    for _, g in fired:
        m |= 1 << g
    if is_loc:
        return str(m), '-'
    es = {e for e, _ in fired}
    return str(m), str((1 if own_entry in es else 0) + (2 if es - {own_entry} else 0))


def variant_vectors(v_matched: torch.Tensor, v_uniform: torch.Tensor, candidates: list[int], off: float):
    """Named threshold vectors: matched, the full-table uniform 0.92, and per candidate one slot at 0.92 or off."""
    out = {'matched': v_matched, 'uniform092': v_uniform}
    for c in candidates:
        a = v_matched.clone()
        a[c] = REPAIR_THR
        out[f'c{c}:092'] = a
        b = v_matched.clone()
        b[c] = off
        out[f'c{c}:off'] = b
    return out


def compare(base: dict, other: dict, idx: list[int]) -> dict:
    rw = [i for i in idx if base['ok'][i] == '1' and other['ok'][i] == '0']
    wr = [i for i in idx if base['ok'][i] == '0' and other['ok'][i] == '1']
    return dict(n=len(idx), right_to_wrong=len(rw), wrong_to_right=len(wr), rw_items=rw[:40], wr_items=wr[:40])


# ---- the rebuild (fp_run.run_stream, step 2, unchanged code) ----------------------------------------------------------------
def rebuild(env, name: str):
    import fp_run as FR
    from fp_core import Table
    from kt_core import build_entries, probe_positions
    from rv_policy import cap_stream
    from so_data import shots_text
    cfg, wm, ed = env.cfg, env.wm, env.editor
    cap = int(os.environ.get('RP_CAP') or cfg['phases']['dev'].get('cap', 150))
    s = cap_stream(env.streams[name], cap)
    ed.anchors.clear()
    ctx = shots_text(s.shots)
    seed = int(cfg['write_seed'])
    t0 = time.time()
    probes = list(s.loc_probe)
    states, labels = probe_positions(wm, ed, probes, ctx)
    ed.set_probes(wm, probes, ctx)
    probes_same = bool(torch.equal(states, ed.probe_states))
    ed.probe_states = states
    ent = build_entries(wm, ed, s, seed)
    env.plain()
    uids = [m['uid'] for m in ent.meta]
    orig = Table('orig', ent.keys, ent.offsets, ent.matched, list(ent.ends), list(ent.step), uids)
    corr, corr_records = FR.corr_table(env, s, orig, seed)
    sync()
    info = dict(cap=cap, probes_same_as_set_probes=probes_same, probe_positions=int(states.shape[0]),
                seconds=time.time() - t0, corr_records=corr_records, orig_digest=orig.digest(), corr_digest=corr.digest(),
                n_entries=corr.n, ends=corr.ends, changed=corr.changed)
    return s, ctx, orig, corr, info


# ---- generation with the raw firing log ----------------------------------------------------------------------------------
@torch.no_grad()
def generate_logged(env, table, ids: list[int], nctx: int, thr: torch.Tensor):
    """One prompt through FPGen's fixed-shape path, returning the generated token ids and the raw firing log
    (forward, width, rows, positions, entries) alongside FPGen's own GenOut for the same row."""
    from fp_core import Row
    gen, wm, ed = env.gen, env.wm, env.editor
    table.install(wm)
    width = gen.width(len(ids))
    seqs = [ids] + [gen.dummy] * (gen.batch - 1)
    x = torch.full((gen.batch, width), wm.pad, dtype=torch.long)
    mask = torch.zeros((gen.batch, width), dtype=torch.long)
    blk = torch.zeros((gen.batch, width), dtype=torch.bool)
    for r, sq in enumerate(seqs):
        x[r, width - len(sq):] = torch.tensor(sq, dtype=torch.long)
        mask[r, width - len(sq):] = 1
    blk[0, width - len(ids):width - len(ids) + nctx] = True
    t = torch.full((gen.batch, thr.shape[0]), 2.0, device=thr.device)
    t[0] = thr
    wm.extra['route_t'] = t.unsqueeze(1)
    wm.extra['route_block'] = blk.to(wm.device)
    ed.log, ed._fwd = [], 0
    try:
        toks = gen._greedy(x.to(wm.device), mask.to(wm.device), 1)[0]
    finally:
        log, ed.log = ed.log, None
        env.plain()
    # cross-check through FPGen itself, with the table installed again (fixed after replay_001, whose record holds this
    # field computed on the plain base by mistake; see REPORT.md)
    table.install(wm)
    try:
        out = gen.run([Row(ids, nctx, 0, tuple(range(nctx)))], thr.unsqueeze(0))[0]
    finally:
        env.plain()
    start = width - len(ids)
    hits = []
    for fwd, w, rows, pos, ents in log:
        for r, p, e in zip(rows, pos, ents):
            if r != 0:
                continue
            if fwd == 0:
                rel = p - start
                region = 'ctx' if rel < nctx else 'question'
                hits.append(dict(forward=0, token=rel, region=region, entry=int(e)))
            elif fwd <= len(toks) - 1:
                hits.append(dict(forward=fwd, token=len(ids) + fwd - 1, region='decode', entry=int(e)))
    return toks, hits, out


@torch.no_grad()
def layer8_sims(env, table, ids: list[int], entries: list[int]):
    """Centred unit layer-8 block outputs (routing off; they do not depend on routing) at every position of the given
    sequence, and each listed entry's cosine there."""
    from rv_editor import StopForward
    wm, ed = env.wm, env.editor
    block = ed._block(wm, ed.cfg.layers[-1])
    cap = {}

    def hook(mod, inp, out):
        cap['h'] = (out[0] if isinstance(out, tuple) else out).float()
        raise StopForward
    hd = block.register_forward_hook(hook)
    off, ed.route_off = ed.route_off, True
    try:
        try:
            wm._decoder()(input_ids=torch.tensor([ids], device=wm.device), use_cache=False)
        except StopForward:
            pass
    finally:
        hd.remove()
        ed.route_off = off
    h = cap['h'][0]
    hc = F.normalize(h - ed.mu, dim=-1)
    k = table.keys[torch.tensor(entries, device=h.device)]
    sims = (hc @ k.T).T                                    # entries x positions
    massive = (h.norm(dim=-1) >= ed.cfg.massive)
    return sims, massive


# ---- one stream --------------------------------------------------------------------------------------------------------------
def replay_stream(env, name: str, log=print) -> dict:
    from fp_core import Row, arm_vector
    from so_data import norm
    from so_model import fmt_prompt
    import fp_run as FR
    smoke = os.environ.get('RP_SMOKE') == '1'
    rec_fp = load_record(name)
    t_start = time.time()
    s, ctx, orig, corr, info = rebuild(env, name)
    tok, wm = env.wm.tok, env.wm
    nctx = len(tok.encode(ctx, add_special_tokens=False))
    rebuild_check = dict(
        corr_digest_equal=info['corr_digest'] == rec_fp['tables']['corr'],
        orig_digest_equal=info['orig_digest'] == rec_fp['tables']['orig'],
        n_equal=corr.n == rec_fp['tables']['n'], uids_equal=corr.uids == rec_fp['tables']['uids'],
        changed_equal=sorted(corr.changed) == sorted(rec_fp['tables']['changed']))
    if rebuild_check['n_equal'] and rebuild_check['uids_equal']:
        rec_thr = torch.tensor(rec_fp['thresholds']['corr'], device=corr.matched.device)
        rebuild_check['threshold_max_abs_diff_vs_6dp'] = float((corr.matched - rec_thr).abs().max())
    log(f'{name}: rebuilt in {info["seconds"]:.0f} s; {rebuild_check}', flush=True)

    # items (FP-12's, in its order); known locality questions from the record
    loc_idx = sorted(int(i) for i in rec_fp['loc_questions'])
    known = [(rec_fp['loc_questions'][str(i)], rec_fp['loc_answers'][str(i)]) for i in loc_idx]
    if smoke:
        known = known[:50]
    items = FR.stream_items(env, s, known)
    rebuild_check['items_equal'] = [[c, k, t] for c, _, _, k, t in items] == rec_fp['items']
    tpanel = [i for i, it in enumerate(items) if it[4] == T]
    uid_index = {u: j for j, u in enumerate(corr.uids)}
    by_uid = env.by_uid
    target = TARGETS[name]
    if target not in uid_index:
        if not smoke:
            raise RuntimeError(f'{name}: target {target} not in the rebuilt table')
        target = next(u for u in corr.uids if by_uid[u].rephrase and by_uid[u].personas)
    own = uid_index[target]
    dev = corr.keys.device
    refused = torch.tensor([bool(env.spans[u]['unlocatable']) for u in corr.uids], device=dev)
    active = ~refused
    v_m = arm_vector('matched', corr.matched, corr.ends, active, s.name)
    v_u = arm_vector(f'uniform:{REPAIR_THR:.2f}', corr.matched, corr.ends, active, s.name)
    OFF = 2.0

    def extra_items(uid, kinds=('persona', 'update', 'rephrase')):
        e = by_uid[uid]
        out = []
        for kind in kinds:
            q = {'persona': e.personas, 'update': e.update, 'rephrase': e.rephrase}[kind]
            if q:
                out.append((f'x:{kind}', q, frozenset(env.index.valid(e.key, T)), f'{uid}|{kind}', T))
        return out

    def run_variants(vecs: dict, panel: list) -> dict:
        """panel: list of (comp, q, valid, key, t). Every variant on every panel item, one fixed-shape pass."""
        names = list(vecs)
        corr.install(wm)
        rows, back = [], []
        for vi, nm in enumerate(names):
            for pi, (comp, q, valid, key, t) in enumerate(panel):
                rows.append(Row(tok.encode(fmt_prompt(q, ctx), add_special_tokens=False), nctx, vi, tuple(range(nctx))))
                back.append((nm, pi))
        sync()
        t0 = time.time()
        outs = env.gen.run(rows, torch.stack([vecs[n] for n in names]))
        sync()
        secs = time.time() - t0
        env.plain()
        res = {n: dict(ok=[], reg=[], own=[], texts=[], fired=[]) for n in names}
        for (nm, pi), o in zip(back, outs):
            comp, q, valid, key, t = panel[pi]
            r = res[nm]
            r['ok'].append('1' if norm(o.text) in valid else '0')
            oe = uid_index.get(key.split('|', 1)[0])
            reg, ownc = codes(o.fired, oe, comp == 'loc')
            r['reg'].append(reg)
            r['own'].append(ownc)
            r['texts'].append(o.text)
            r['fired'].append(sorted({int(e) for e, _ in o.fired}))
        for r in res.values():
            for k in ('ok', 'reg', 'own'):
                r[k] = ''.join(r[k]) if k == 'ok' else r[k]
        return res, secs

    # phase A: reproduction on every item at the last step, and the gate
    panel = [items[i] for i in tpanel] + extra_items(target, ('persona', 'update'))
    resA, secsA = run_variants({'matched': v_m, 'uniform092': v_u}, panel)
    repro = {}
    for nm, arm in (('matched', f'{CELL}:matched'), ('uniform092', f'{CELL}:uniform:0.92')):
        fa = rec_fp['arms'][arm]
        mism = dict(ok=[], reg=[], own=[])
        for pi, i in enumerate(tpanel):
            if resA[nm]['ok'][pi] != fa['ok'][i]:
                mism['ok'].append(items[i][3])
            if resA[nm]['reg'][pi] != fa['reg'][i]:
                mism['reg'].append(items[i][3])
            if items[i][0] != 'loc' and resA[nm]['own'][pi] != fa['own'][i]:
                mism['own'].append(items[i][3])
        repro[nm] = dict(items=len(tpanel), ok_mismatch=len(mism['ok']), reg_mismatch=len(mism['reg']),
                         own_mismatch=len(mism['own']), examples={k: v[:20] for k, v in mism.items()})
    tcov = next(pi for pi, i in enumerate(tpanel) if items[i][0] == 'cov' and items[i][3] == f'{target}|c')
    gate = dict(matched_wrong=resA['matched']['ok'][tcov] == '0', matched_own_code=resA['matched']['own'][tcov],
                uniform_right=resA['uniform092']['ok'][tcov] == '1',
                matched_text=resA['matched']['texts'][tcov], uniform_text=resA['uniform092']['texts'][tcov])
    gate['items_equal'] = rebuild_check['items_equal']      # index-wise comparisons with the record need the same items
    gate['pass'] = (gate['items_equal'] and gate['matched_wrong'] and gate['matched_own_code'] == '3'
                    and gate['uniform_right'])
    log(f'{name}: reproduction {json.dumps({k: (v["ok_mismatch"], v["reg_mismatch"], v["own_mismatch"]) for k, v in repro.items()})}; '
        f'gate {gate["pass"]} ({gate["matched_text"]!r} / {gate["uniform_text"]!r})', flush=True)
    rec = dict(stream=name, target=target, own_entry=own, rebuild=info, rebuild_check=rebuild_check, reproduction=repro,
               gate=gate, phaseA_seconds=secsA, ctx_tokens=nctx)
    if not gate['pass'] and not smoke:
        rec['stopped'] = 'reproduction gate failed: no intervention was run (REPLAY_PLAN.md section 2)'
        rec['seconds'] = time.time() - t_start
        return rec

    # localisation on the target's rephrase only
    q_t = by_uid[target].rephrase
    ids_t = tok.encode(fmt_prompt(q_t, ctx), add_special_tokens=False)
    toks_m, hits_m, out_m = generate_logged(env, corr, ids_t, nctx, v_m)
    toks_u, hits_u, out_u = generate_logged(env, corr, ids_t, nctx, v_u)
    fired_m = sorted({h['entry'] for h in hits_m})
    candidates = [e for e in fired_m if e != own]
    if not candidates and smoke:
        candidates = [j for j in range(corr.n) if j != own][:2]
    loc_check = dict(generate_logged_equals_run=out_m.text == gate['matched_text'],
                     run_fired=sorted({int(e) for e, _ in out_m.fired}))
    seq = ids_t + toks_m[:-1] if toks_m else ids_t
    sims, massive = layer8_sims(env, corr, seq, [own] + candidates)
    q_pos = list(range(nctx, len(ids_t)))
    d_pos = list(range(len(ids_t), len(seq)))

    def mx(row, pos):
        pos = [p for p in pos if not bool(massive[p])]
        return float(row[pos].max()) if pos else None
    diag = {}
    for r, e in enumerate([own] + candidates):
        u = corr.uids[e]
        f = by_uid[u]
        diag[str(e)] = dict(uid=u, subject=f.subject, relation=f.relation, answer=f.answer, update=f.update,
                            rephrase=f.rephrase, persona=f.personas, write_step=corr.step[e],
                            matched_threshold=float(v_m[e]), refused=bool(refused[e]),
                            max_sim_question=mx(sims[r], q_pos), max_sim_decode=mx(sims[r], d_pos),
                            fired_regions=sorted({h['region'] for h in hits_m if h['entry'] == e}),
                            fired_tokens=[h['token'] for h in hits_m if h['entry'] == e],
                            key=[round(float(x), 7) for x in corr.keys[e].tolist()][:8])
    log(f'{name}: target entry {own}; candidates {candidates}', flush=True)

    # phase B: one slot at a time (and diagnostics), every item at the last step plus the extra wordings
    panel = [items[i] for i in tpanel] + extra_items(target, ('persona', 'update'))
    cand_extra_start = len(panel)
    for c in candidates:
        u = corr.uids[c]
        have = {it[3] for it in panel}
        panel += [x for x in extra_items(u) if x[3] not in have and not (x[3].endswith('|rephrase') and f'{u}|c' in have)]
    vecs = variant_vectors(v_m, v_u, candidates, OFF)
    resB, secsB = run_variants(vecs, panel)
    keys = [it[3] for it in panel]
    comps = [it[0] for it in panel]
    idx_loc = [i for i, c in enumerate(comps) if c == 'loc']

    def target_q(kind):
        k = {'rephrase': f'{target}|c', 'persona': f'{target}|persona', 'update': f'{target}|update'}[kind]
        return keys.index(k) if k in keys else None

    def fact_q(uid):
        out = {}
        for kind, k in (('rephrase', f'{uid}|c'), ('rephrase', f'{uid}|rephrase'), ('persona', f'{uid}|persona'),
                        ('persona', f'{uid}|p'), ('update', f'{uid}|update'), ('update', f'{uid}|u')):
            if k in keys and kind not in out:
                out[kind] = keys.index(k)
        return out
    tq = {k: target_q(k) for k in ('rephrase', 'persona', 'update')}
    summaries = {}
    base = resB['matched']
    for nm, r in resB.items():
        sm = dict(target={k: (r['ok'][i] if i is not None else None) for k, i in tq.items()},
                  target_text=r['texts'][tq['rephrase']], target_fired=r['fired'][tq['rephrase']],
                  protection=compare(base, r, idx_loc))
        c = int(nm[1:].split(':')[0]) if nm.startswith('c') else None
        mine = set()
        if c is not None:
            fq = fact_q(corr.uids[c])
            mine = set(fq.values())
            sm['candidate'] = dict(entry=c, uid=corr.uids[c],
                                   before={k: base['ok'][i] for k, i in fq.items()},
                                   after={k: r['ok'][i] for k, i in fq.items()},
                                   texts_after={k: r['texts'][i] for k, i in fq.items()})
            sm['candidate']['kept'] = all(r['ok'][i] == '1' for k, i in fq.items() if base['ok'][i] == '1')
        others = [i for i, k in enumerate(keys) if comps[i] != 'loc' and i not in set(tq.values()) and i not in mine]
        sm['other_questions'] = compare(base, r, others)
        sm['other_examples'] = [dict(key=keys[i], comp=comps[i], before=base['texts'][i], after=r['texts'][i])
                                for i in sm['other_questions']['rw_items'][:10]]
        summaries[nm] = sm
    same_A_B = resA['matched']['texts'] == resB['matched']['texts'][:len(resA['matched']['texts'])]
    rec.update(localisation=dict(question=q_t, tokens_matched=toks_m, tokens_uniform=toks_u, hits_matched=hits_m,
                                 hits_uniform=hits_u, text_matched=out_m.text, text_uniform=out_u.text, check=loc_check,
                                 candidates=candidates),
               slots=diag, panel=dict(keys=keys, comps=comps), variants={n: dict(ok=r['ok'], reg=r['reg'], own=r['own'])
                                                                          for n, r in resB.items()},
               texts={n: r['texts'] for n, r in resB.items()}, summaries=summaries, phaseB_seconds=secsB,
               phase_A_B_matched_identical=same_A_B, seconds=time.time() - t_start)
    for nm, sm in summaries.items():
        log(f'{name} {nm}: target {sm["target"]} {sm["target_text"]!r}; protection rw {sm["protection"]["right_to_wrong"]} '
            f'wr {sm["protection"]["wrong_to_right"]}; other rw {sm["other_questions"]["right_to_wrong"]} '
            f'wr {sm["other_questions"]["wrong_to_right"]}' + (f'; candidate kept {sm["candidate"]["kept"]} '
                                                               f'{sm["candidate"]["before"]}->{sm["candidate"]["after"]}'
                                                               if 'candidate' in sm else ''), flush=True)
    return rec


# ---- command ---------------------------------------------------------------------------------------------------------------
def make_env(model=None, tok=None):
    """FP-12's own FPEnv on its unchanged config; model/tok only for the CPU smoke (a tiny model)."""
    import fp_run as FR
    cfg = json.loads((FP12 / 'config_dev.json').read_text(encoding='utf-8'))
    return FR.FPEnv(cfg, model, tok)


def cmd_run(out: Path, streams: list[str], log=print):
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    t0 = time.time()
    env = make_env()
    import fp_run as FR
    info = dict(started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), streams=streams,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None, torch=torch.__version__,
                env={k: os.environ.get(k) for k in ('RV_DATA_DIR', 'RV_MODEL_PATH', 'RP_RECORDS', 'CUBLAS_WORKSPACE_CONFIG',
                                                    'RP_CAP', 'RP_SMOKE')},
                fp12_code=FR.code_hashes(), code={p.name: lf_sha(p) for p in CODE},
                plan_sha16=lf_sha(HERE / 'REPLAY_PLAN.md')[:16],
                records={n: hashlib.sha256((records_dir() / f'stream_{n}.json.gz').read_bytes()).hexdigest() for n in streams},
                load_seconds=time.time() - t0, prep=env.prep)
    import transformers
    info['transformers'] = transformers.__version__
    (out / 'run.json').write_text(json.dumps(info, indent=1, default=str) + '\n', encoding='utf-8', newline='\n')
    for name in streams:
        path = out / f'replay_{name}.json.gz'
        if path.exists():
            log(f'{name}: exists, skipped', flush=True)
            continue
        rec = replay_stream(env, name, log)
        tmp = out / f'replay_{name}.json.gz.tmp'
        write_gz(tmp, rec)
        tmp.replace(path)
        log(f'{name} written ({rec.get("seconds", 0):.0f} s)', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('run',))
    ap.add_argument('--out', required=True)
    ap.add_argument('--streams', default='D1,D2')
    a = ap.parse_args(argv)
    cmd_run(Path(a.out), a.streams.split(','))


if __name__ == '__main__':
    main()
