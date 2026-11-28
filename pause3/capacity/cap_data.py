"""限容量知识写入：角色清单（只用 CPU，不调模型）。规则见 RUN_PLAN.md 第 1 节。

  python cap_data.py build OUT_DIR [--prefixes dev-00:dev-07]

读本地 WikiBigEdit（RV_DATA_DIR 或 pause2/data/wikibigedit），用 pause2 旧实验自己的构建器重建暴露集合，筛出可用事实，
按连通组分开发/确认与前缀池，为指定的开发前缀构流（预载 64、首次候选 16、未来池 64、4 份未来）并排好保护题候选；
公开材料取 FP-12 的开发配置（D0 的格式示例与 2,000 个探针、RV-09 的 dev 半区中心语料）。确认组只记分配规则与数量。
输出 public.json.gz、roles_dev.json.gz、manifest.json（计数、交叠核对与文件 SHA-256），gzip 的 mtime 固定为 0。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2EXP = HERE.parents[1] / 'pause2' / 'experiments'
for d in ('self_observation_008', 'reversal_pilot_009', 'key_thresholds_010', 'editor_compare_011',
          'field_prefix_ablation_012'):
    if str(P2EXP / d) not in sys.path:
        sys.path.insert(0, str(P2EXP / d))

from so_data import FactIndex, build_streams, h, load_edits, norm, shots_text, split_halves  # noqa: E402

DATA = Path('E:/research/pause2/data/wikibigedit')
GROUPS, PER_GROUP = 8, 8
N_PRELOAD, N_FIRST, N_POOL8, N_FUTURES, N_DRAW = 64, 16, 64, 4, 16
N_PREFIX_SLOTS, N_PROT_SLOTS = 64, 64
OLD_ARGS = dict(n_pilot=2, n_dev=8, edits_per_stream=1600, n_shots=2)
OLD_LOC = dict(loc_probe=2000, loc_hidden=12000)       # covers every old probe/hidden pool (first 14,000 per stream)


# ---- small helpers ---------------------------------------------------------------------------------------------
def group_of(subject_id: str, relation_id: str) -> int:
    """PLAN §1: SHA-256 of the UTF-8 string 'cap1|subject_id|relation_id', first 8 bytes unsigned big-endian, mod 8."""
    d = hashlib.sha256(f'cap1|{subject_id}|{relation_id}'.encode('utf-8')).digest()
    return int.from_bytes(d[:8], 'big') % GROUPS


def occurrences(text: str, sub: str) -> list[int]:
    out, i = [], text.find(sub)
    while i >= 0:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def locate(question: str, subject: str | None):
    """(start, end) of the subject's unique occurrence in question.strip(): exact case first, then case-insensitive
    (only where lower() keeps lengths); None when it is missing or not unique."""
    q, s = question.strip(), (subject or '').strip()
    if not s:
        return None
    occ = occurrences(q, s)
    if len(occ) == 1:
        return occ[0], occ[0] + len(s)
    if not occ:
        ql, sl = q.lower(), s.lower()
        if len(ql) == len(q) and len(sl) == len(s):
            occ = occurrences(ql, sl)
            if len(occ) == 1:
                return occ[0], occ[0] + len(s)
    return None


def write_gz(path: Path, obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    with open(path, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
        g.write(data)


def read_gz(path: Path):
    with gzip.open(path, 'rb') as g:
        return json.loads(g.read().decode('utf-8'))


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_list(xs) -> str:
    return hashlib.sha256(json.dumps(list(xs), ensure_ascii=False).encode('utf-8')).hexdigest()


# ---- exposure ----------------------------------------------------------------------------------------------------
def exposure(edits, log=print):
    """Subjects, fact keys and normalised texts that pause2's WikiBigEdit experiments touched (RUN_PLAN §1)."""
    from rv_policy import bucket_of, corpus, spare_rows
    halves = split_halves(edits)
    sub, key, txt = set(), set(), set()
    counts = Counter()

    def rows(rs, tag):
        for e in rs:
            sub.add(e.subject_id)
            key.add(e.key)
            txt.update(norm(t) for t in (e.update, e.rephrase, e.personas) if t)
            counts[tag] += 1

    for half in ('dev', 'confirm'):
        big = build_streams(edits, 8, half=half, **OLD_ARGS, **OLD_LOC)
        base = build_streams(edits, 8, half=half, loc_probe=2000, loc_hidden=6000, **OLD_ARGS)
        for s in big:
            rows(s.edits, f'{half}_stream_rows')
            txt.update(norm(q) for q in s.loc_probe)
            txt.update(norm(q) for q, _ in s.loc_hidden)
            counts[f'{half}_loc_questions'] += len(s.loc_probe) + len(s.loc_hidden)
            txt.update(norm(q) for q, _ in s.shots)
        shot_q = {norm(q) for s in big for q, _ in s.shots}
        rows([e for e in edits if halves[e.relation_id] == half and norm(e.update) in shot_q], f'{half}_shot_rows')
        sp = spare_rows(edits, base, halves, half)
        cq = corpus(sp, {6, 7, 8, 9}, 20000)
        ct = {norm(q[len('Q: '):-len('\nA:')]) for q in cq}
        rows([e for e in sp if norm(e.update) in ct], f'{half}_corpus_rows')
        txt.update(ct)
        log(f'exposure: {half} half done', flush=True)
    rows([e for e in edits if halves[e.relation_id] == 'dev' and bucket_of(e.subject_id) in (2, 3, 4, 5)
          and e.step >= 6 and e.rephrase], 'rv09_future_superset_rows')
    return sub, key, txt, dict(counts, subjects=len(sub), keys=len(key), texts=len(txt))


# ---- eligible facts ------------------------------------------------------------------------------------------------
def eligible(edits, index: FactIndex, ex_sub, ex_key, ex_txt):
    """Rows usable as facts, as dicts, plus the count of rows removed at each step (RUN_PLAN §1)."""
    from ec_data import malformed
    out, drop = [], Counter()
    single = {}
    for k, es in index.by_key.items():
        single[k] = k not in index.multi and len({norm(e.answer) for e in es}) == 1
    for e in edits:
        texts = [norm(t) for t in (e.update, e.rephrase, e.personas) if t]
        if e.subject_id in ex_sub or e.key in ex_key or any(t in ex_txt for t in texts):
            drop['exposed'] += 1
            continue
        if not e.rephrase or norm(e.rephrase) == norm(e.update):
            drop['no_independent_rephrase'] += 1
            continue
        if not single[e.key]:
            drop['multi_or_versioned_key'] += 1
            continue
        if malformed(e.subject, e.update):
            drop['malformed_subject'] += 1
            continue
        span = locate(e.update, e.subject)
        if span is None:
            drop['subject_not_unique_in_question'] += 1
            continue
        if not (e.answer or '').strip():
            drop['no_answer'] += 1
            continue
        q = e.update.strip()
        persona = e.personas if (e.personas and norm(e.personas) not in (norm(e.update), norm(e.rephrase))) else None
        out.append(dict(uid=e.uid, step=e.step, subject=e.subject, subject_id=e.subject_id, relation=e.relation,
                        relation_id=e.relation_id, question=e.update, answer=e.answer, rephrase=e.rephrase,
                        persona=persona, span=[span[0], span[1]], span_text=q[span[0]:span[1]],
                        group=group_of(e.subject_id, e.relation_id),
                        valid=sorted(index.valid(e.key, e.step))))
    drop['kept'] = len(out)
    return out, dict(drop)


def fact_texts(f) -> set:
    return {norm(t) for t in (f['question'], f['rephrase'], f['persona']) if t}


# ---- connected groups, roles, prefix pools ---------------------------------------------------------------------------
def components(facts):
    parent = list(range(len(facts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = {}
    for i, f in enumerate(facts):
        for link in [('s', f['subject_id'])] + [('t', t) for t in sorted(fact_texts(f))]:
            if link in first:
                union(i, first[link])
            else:
                first[link] = i
    members = defaultdict(list)
    for i in range(len(facts)):
        members[find(i)].append(i)
    cid = {}
    for root, idx in members.items():
        c = min(facts[i]['uid'] for i in idx)
        for i in idx:
            cid[i] = c
    return cid, len(members)


def assign(facts, cid):
    """role ('dev'/'conf') and prefix name of every fact (RUN_PLAN §1)."""
    out = []
    for i, f in enumerate(facts):
        c = cid[i]
        role = ('dev', 'conf')[h('cap1-role', c) % 2]
        slot = h('cap1-prefix', role, c) % N_PREFIX_SLOTS
        out.append((role, f'{role}-{slot:02d}'))
    return out


# ---- one prefix ----------------------------------------------------------------------------------------------------
def build_prefix(name: str, pool: list[dict]):
    used_s, used_t = set(), set()

    def ok(f):
        return f['subject_id'] not in used_s and not (fact_texts(f) & used_t)

    def take(f):
        used_s.add(f['subject_id'])
        used_t.update(fact_texts(f))

    cand = sorted((f for f in pool if f['step'] <= 5), key=lambda f: (f['step'], h('cap1-preload', name, f['uid'])))
    filled, preload = [0] * GROUPS, []
    for f in cand:
        if filled[f['group']] < PER_GROUP and ok(f):
            take(f)
            preload.append(f)
            filled[f['group']] += 1
            if len(preload) == N_PRELOAD:
                break
    if len(preload) != N_PRELOAD:
        raise RuntimeError(f'{name}: preload has {len(preload)} facts, groups {filled}')

    def first_n(step, salt, n):
        out = []
        for f in sorted((f for f in pool if f['step'] == step), key=lambda f: h(salt, name, f['uid'])):
            if ok(f):
                take(f)
                out.append(f)
                if len(out) == n:
                    return out
        raise RuntimeError(f'{name}: window {step + 1} has only {len(out)} usable facts')

    w7 = first_n(6, 'cap1-w7', N_FIRST)
    x, y = [f['uid'] for f in w7[0::2]], [f['uid'] for f in w7[1::2]]
    bit = h('cap1-ab', name) % 2
    a, b = (x, y) if bit == 0 else (y, x)
    w8 = first_n(7, 'cap1-w8', N_POOL8)
    futures = []
    for j in range(N_FUTURES):
        drawn = [f['uid'] for f in sorted(w8, key=lambda f: h('cap1-future', name, j, f['uid']))[:N_DRAW]]
        fx, fy = drawn[0::2], drawn[1::2]
        fb = h('cap1-future-ab', name, j) % 2
        fa, fbb = (fx, fy) if fb == 0 else (fy, fx)
        futures.append(dict(j=j, drawn=drawn, X=fx, Y=fy, bit=fb, A=fa, B=fbb))
    facts = {f['uid']: f for f in preload + w7 + w8}
    return dict(name=name, facts=facts, preload=[f['uid'] for f in preload],
                first=dict(order=[f['uid'] for f in w7], X=x, Y=y, bit=bit, A=a, B=b),
                pool8=[f['uid'] for f in w8], futures=futures,
                pool_rows=dict(Counter(str(f['step']) for f in pool)))


# ---- protection candidates -----------------------------------------------------------------------------------------
def loc_pool(edits, ex_txt, fact_text_all):
    """Distinct unexposed locality questions with one unambiguous answer, not equal to any eligible fact text."""
    seen, answers = {}, defaultdict(set)
    for e in edits:
        if not (e.loc and e.loc_ans):
            continue
        q = norm(e.loc)
        if not q or q in ex_txt or q in fact_text_all:
            continue
        answers[q].add(norm(e.loc_ans))
        if q not in seen:
            seen[q] = (e.loc, e.loc_ans)
    out = {q: v for q, v in seen.items() if len(answers[q]) == 1}
    return out, dict(distinct=len(seen), ambiguous_answer=len(seen) - len(out), kept=len(out))


def prot_slot(name: str) -> int:
    role, i = name.split('-')
    return int(i) + (0 if role == 'dev' else 32)


def protection_for(name: str, locs: dict, subjects: list[str]):
    slot = prot_slot(name)
    qs = sorted((q for q in locs if h('cap1-prot', q) % N_PROT_SLOTS == slot), key=lambda q: h('cap1-prot-order', name, q))
    pats = [re.compile(r'(?<!\w)' + re.escape(s) + r'(?!\w)') for s in sorted({norm(s) for s in subjects if norm(s)})]
    keep, dropped = [], 0
    for q in qs:
        if any(p.search(q) for p in pats):
            dropped += 1
            continue
        keep.append(dict(nq=q, question=locs[q][0], answer=locs[q][1]))
    return keep, dict(slot=slot, pool=len(qs), mentions_subject=dropped, candidates=len(keep))


# ---- public materials (FP-12 dev configuration) -----------------------------------------------------------------------
def public_materials(edits, windows):
    import fp_data
    args = dict(n_pilot=2, n_dev=8, edits_per_stream=1600, loc_probe=2000, loc_hidden=6000, n_shots=2)
    streams, corpus, _ = fp_data.kt10_half(edits, len(windows), args, dict(buckets=[6, 7, 8, 9], n=20000))
    d0 = streams['D0']
    shots = [list(x) for x in d0.shots]
    return dict(source='FP-12 config_dev.json: D0 shots and 2,000 public probes; RV-09 dev-half routing-centre corpus',
                shots=shots, context=shots_text(d0.shots), probes=list(d0.loc_probe), corpus=list(corpus),
                sha=dict(probes=sha_list(d0.loc_probe), corpus=sha_list(corpus), shots=sha_list(shots)))


# ---- build -----------------------------------------------------------------------------------------------------------
def parse_prefixes(spec: str) -> list[str]:
    a, b = spec.split(':')
    ra, ia = a.split('-')
    rb, ib = b.split('-')
    if ra != rb or ra != 'dev':
        raise SystemExit('only dev prefixes are built in this round')
    return [f'dev-{i:02d}' for i in range(int(ia), int(ib) + 1)]


def build(out: Path, prefixes: list[str], data_dir=None, log=print):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    edits, windows, skipped = load_edits(data_dir or os.environ.get('RV_DATA_DIR') or DATA, expect_steps=8)
    index = FactIndex(edits)
    log(f'{len(edits)} rows loaded ({time.time() - t0:.0f} s)', flush=True)
    ex_sub, ex_key, ex_txt, ex_counts = exposure(edits, log)
    facts, drops = eligible(edits, index, ex_sub, ex_key, ex_txt)
    cid, n_comp = components(facts)
    roles = assign(facts, cid)
    by_prefix = defaultdict(list)
    role_rows, role_comp = Counter(), defaultdict(set)
    for i, (f, (role, name)) in enumerate(zip(facts, roles)):
        by_prefix[name].append(f)
        role_rows[role] += 1
        role_comp[role].add(cid[i])
    # overlap checks over all eligible facts
    sub_role, txt_role = defaultdict(set), defaultdict(set)
    for f, (role, _) in zip(facts, roles):
        sub_role[f['subject_id']].add(role)
        for t in fact_texts(f):
            txt_role[t].add(role)
    fact_text_all = set(txt_role)
    locs, loc_counts = loc_pool(edits, ex_txt, fact_text_all)
    pub = public_materials(edits, windows)
    pub_txt = {norm(q) for q in pub['probes']} | {norm(q[len('Q: '):-len('\nA:')]) for q in pub['corpus']} \
        | {norm(q) for q, _ in pub['shots']}
    built, prot_info = {}, {}
    for name in prefixes:
        p = build_prefix(name, by_prefix[name])
        subjects = [f['subject'] for f in p['facts'].values()] + [f['span_text'] for f in p['facts'].values()]
        p['protection'], prot_info[name] = protection_for(name, locs, subjects)
        built[name] = p
    # overlap checks among built prefixes and against exposure / public materials / protection
    seen_s, seen_k, seen_t, cross = {}, {}, {}, 0
    for name, p in built.items():
        for f in p['facts'].values():
            for store, val in ((seen_s, f['subject_id']), (seen_k, (f['subject_id'], f['relation_id']))):
                if store.get(val, name) != name:
                    cross += 1
                store[val] = name
            for t in fact_texts(f):
                if seen_t.get(t, name) != name:
                    cross += 1
                seen_t[t] = name
    built_facts = [f for p in built.values() for f in p['facts'].values()]
    prot_q = {c['nq'] for p in built.values() for c in p['protection']}
    overlaps = dict(
        subjects_in_both_roles=sum(1 for v in sub_role.values() if len(v) > 1),
        texts_in_both_roles=sum(1 for v in txt_role.values() if len(v) > 1),
        built_prefixes_sharing_subject_key_or_text=cross,
        built_facts_exposed=sum(1 for f in built_facts if f['subject_id'] in ex_sub
                                or (f['subject_id'], f['relation_id']) in ex_key or fact_texts(f) & ex_txt),
        built_facts_in_public_materials=sum(1 for f in built_facts if fact_texts(f) & pub_txt),
        protection_exposed=len(prot_q & ex_txt), protection_equal_fact_text=len(prot_q & fact_text_all),
        protection_in_public_materials=len(prot_q & pub_txt),
        protection_shared_between_prefixes=sum(len(p['protection']) for p in built.values()) - len(prot_q))
    for name, p in built.items():
        fut = [set(x['drawn']) for x in p['futures']]
        p['future_overlap'] = [[len(fut[i] & fut[j]) for j in range(len(fut))] for i in range(len(fut))]
    write_gz(out / 'public.json.gz', pub)
    write_gz(out / 'roles_dev.json.gz', dict(prefixes=built, rule='RUN_PLAN.md section 1'))
    pool_sizes = {r: Counter() for r in ('dev', 'conf')}
    for name, fs in by_prefix.items():
        pool_sizes[name.split('-')[0]][name] = len(fs)
    man = dict(
        built=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rows=len(edits), windows=windows,
        rows_skipped_by_loader=skipped, exposure=ex_counts, eligibility=drops, components=n_comp,
        roles=dict(rows=dict(role_rows), components={k: len(v) for k, v in role_comp.items()}),
        prefix_pool_rows={r: dict(min=min(c.values()), max=max(c.values()), n=len(c)) for r, c in pool_sizes.items()},
        protection_source=loc_counts, protection=prot_info, overlaps=overlaps,
        prefixes={n: dict(pool_rows=p['pool_rows'], future_overlap=p['future_overlap'], protection=prot_info[n],
                          first_bit=p['first']['bit'], future_bits=[x['bit'] for x in p['futures']],
                          preload_groups=dict(Counter(p['facts'][u]['group'] for u in p['preload'])),
                          personas=sum(1 for f in p['facts'].values() if f['persona']))
                  for n, p in built.items()},
        public_sha=pub['sha'],
        files={n: sha(out / n) for n in ('public.json.gz', 'roles_dev.json.gz')})
    (out / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8', newline='\n')
    log(f'built {len(built)} prefixes in {time.time() - t0:.0f} s; overlaps {overlaps}', flush=True)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('build',))
    ap.add_argument('out')
    ap.add_argument('--prefixes', default='dev-00:dev-07')
    a = ap.parse_args(argv)
    build(Path(a.out), parse_prefixes(a.prefixes))


if __name__ == '__main__':
    main()
