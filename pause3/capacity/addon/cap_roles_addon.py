"""A2 and A3 role lists (capacity/addon/PLAN_A23.md §1), CPU only, no model.

  python cap_roles_addon.py build ADDON_DIR      roles_a2 (dev-48..dev-63), roles_a3 (conf-00..conf-31), audits
  python cap_roles_addon.py audit ADDON_DIR      redo the audits only

A3 calls the original cap_data.build unchanged except for eight common futures per prefix. A2 calls it with two
replacements: the first offer takes, in the original window-7 hash order and under the original subject/text rules,
2 facts from each of groups 0-3 (batch X) and 2 from each of groups 4-7 (batch Y); protection candidates come from the
tail of buckets 0-7 after the questions the first batch checked, split in two by h('cap1-addon-prot', q) % 2.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = HERE.parent
sys.path.insert(0, str(CAP))
import cap_core as CC  # noqa: E402
import cap_data as CD  # noqa: E402

A2_PREFIXES = [f'dev-{i:02d}' for i in range(48, 64)]
A3_PREFIXES = [f'conf-{i:02d}' for i in range(32)]
A3_FUTURES = 8
LEFT, RIGHT, PER_GROUP_FIRST = (0, 1, 2, 3), (4, 5, 6, 7), 2
FIRST_ROLES = CAP / 'data' / 'roles'
EXT_ROLES = CAP / 'data' / 'roles_ext'
FIRST_RUN = CAP / 'runs' / 'cap_dev1'


# ---- A2 protection: the tail of buckets 0-7 ---------------------------------------------------------------------------
def first_batch_checked() -> dict:
    """g -> the normalised questions dev-0g's first run checked (the first N_g of its candidate order)."""
    roles = CD.read_gz(FIRST_ROLES / 'roles_dev.json.gz')['prefixes']
    out = {}
    for g in range(8):
        name = f'dev-{g:02d}'
        rec = CD.read_gz(FIRST_RUN / f'prefix_{name}.json.gz')
        n = rec['protection']['checked']
        cands = roles[name]['protection']
        chosen = {CD.norm(q) for q in rec['protection']['questions']}
        used = {c['nq'] for c in cands[:n]}
        if not chosen <= used:
            raise RuntimeError(f'{name}: chosen protection questions lie outside the first {n} candidates')
        out[g] = dict(n=n, used=used, chosen=chosen)
    return out


_CHECKED: dict | None = None


def a2_bucket(name: str) -> tuple[int, int]:
    role, i = name.split('-')
    k = int(i) - 48
    if role != 'dev' or not 0 <= k < 16:
        raise ValueError(f'{name} is not an A2 prefix')
    return k % 8, k // 8


def protection_for_a2(name: str, locs: dict, subjects: list[str]):
    g, half = a2_bucket(name)
    used = _CHECKED[g]['used']
    qs = sorted((q for q in locs if CD.h('cap1-prot', q) % CD.N_PROT_SLOTS == g and q not in used
                 and CD.h('cap1-addon-prot', q) % 2 == half), key=lambda q: CD.h('cap1-prot-order', name, q))
    pats = [re.compile(r'(?<!\w)' + re.escape(s) + r'(?!\w)') for s in sorted({CD.norm(s) for s in subjects if CD.norm(s)})]
    keep, dropped = [], 0
    for q in qs:
        if any(p.search(q) for p in pats):
            dropped += 1
            continue
        keep.append(dict(nq=q, question=locs[q][0], answer=locs[q][1]))
    return keep, dict(slot=g, half=half, first_batch_checked=_CHECKED[g]['n'], pool=len(qs), mentions_subject=dropped,
                      candidates=len(keep))


# ---- A2 first offer: two facts per group, batch X in groups 0-3 and Y in groups 4-7 ----------------------------------------
def build_prefix_a2(name: str, pool: list[dict]):
    """cap_data.build_prefix with PLAN_A23 §1's first offer; preload, window-8 pool and futures unchanged."""
    used_s, used_t = set(), set()

    def ok(f):
        return f['subject_id'] not in used_s and not (CD.fact_texts(f) & used_t)

    def take(f):
        used_s.add(f['subject_id'])
        used_t.update(CD.fact_texts(f))

    cand = sorted((f for f in pool if f['step'] <= 5), key=lambda f: (f['step'], CD.h('cap1-preload', name, f['uid'])))
    filled, preload = [0] * CD.GROUPS, []
    for f in cand:
        if filled[f['group']] < CD.PER_GROUP and ok(f):
            take(f)
            preload.append(f)
            filled[f['group']] += 1
            if len(preload) == CD.N_PRELOAD:
                break
    if len(preload) != CD.N_PRELOAD:
        raise RuntimeError(f'{name}: preload has {len(preload)} facts, groups {filled}')
    X, Y, nx, ny, order = [], [], Counter(), Counter(), []
    for f in sorted((f for f in pool if f['step'] == 6), key=lambda f: CD.h('cap1-w7', name, f['uid'])):
        g = f['group']
        if g in LEFT and nx[g] < PER_GROUP_FIRST and ok(f):
            take(f)
            X.append(f)
            nx[g] += 1
            order.append(f)
        elif g in RIGHT and ny[g] < PER_GROUP_FIRST and ok(f):
            take(f)
            Y.append(f)
            ny[g] += 1
            order.append(f)
        if len(X) == len(Y) == len(LEFT) * PER_GROUP_FIRST:
            break
    else:
        raise RuntimeError(f'{name}: window 7 gives X groups {dict(nx)} and Y groups {dict(ny)}')
    x, y = [f['uid'] for f in X], [f['uid'] for f in Y]
    bit = CD.h('cap1-ab', name) % 2
    a, b = (x, y) if bit == 0 else (y, x)

    w8 = []
    for f in sorted((f for f in pool if f['step'] == 7), key=lambda f: CD.h('cap1-w8', name, f['uid'])):
        if ok(f):
            take(f)
            w8.append(f)
            if len(w8) == CD.N_POOL8:
                break
    if len(w8) != CD.N_POOL8:
        raise RuntimeError(f'{name}: window 8 has only {len(w8)} usable facts')
    futures = []
    for j in range(CD.N_FUTURES):
        drawn = [f['uid'] for f in sorted(w8, key=lambda f: CD.h('cap1-future', name, j, f['uid']))[:CD.N_DRAW]]
        fx, fy = drawn[0::2], drawn[1::2]
        fb = CD.h('cap1-future-ab', name, j) % 2
        fa, fbb = (fx, fy) if fb == 0 else (fy, fx)
        futures.append(dict(j=j, drawn=drawn, X=fx, Y=fy, bit=fb, A=fa, B=fbb))
    facts = {f['uid']: f for f in preload + X + Y + w8}
    return dict(name=name, facts=facts, preload=[f['uid'] for f in preload],
                first=dict(order=[f['uid'] for f in order], X=x, Y=y, bit=bit, A=a, B=b,
                           rule='PLAN_A23 section 1: X two per group 0-3, Y two per group 4-7'),
                pool8=[f['uid'] for f in w8], futures=futures, pool_rows=dict(Counter(str(f['step']) for f in pool)))


# ---- builds ------------------------------------------------------------------------------------------------------------
def build_a3(out: Path):
    old = CD.N_FUTURES
    CD.N_FUTURES = A3_FUTURES
    try:
        return CD.build(out, A3_PREFIXES)
    finally:
        CD.N_FUTURES = old


def build_a2(out: Path):
    global _CHECKED
    _CHECKED = first_batch_checked()
    orig = CD.build_prefix, CD.protection_for
    CD.build_prefix, CD.protection_for = build_prefix_a2, protection_for_a2
    try:
        return CD.build(out, A2_PREFIXES)
    finally:
        CD.build_prefix, CD.protection_for = orig


# ---- audits ------------------------------------------------------------------------------------------------------------
def fact_sets(prefixes: dict):
    subs, keys, texts = set(), set(), set()
    for p in prefixes.values():
        for f in p['facts'].values():
            subs.add(f['subject_id'])
            keys.add((f['subject_id'], f['relation_id']))
            texts |= CD.fact_texts(f)
    return subs, keys, texts


def eviction_lists(P: dict) -> dict:
    """The two public eviction lists of the first offer, from the catalog alone (tensors not needed)."""
    facts = P['facts']

    def items(uids):
        return [CC.Item(u, (facts[u]['subject_id'], facts[u]['relation_id']), CD.norm(facts[u]['answer']),
                        facts[u]['group']) for u in uids]
    t = CC.SlotTable(1)
    ent = {u: (CC.torch.zeros(1), CC.torch.zeros(1), 0.5) for u in P['preload']}
    t, _ = t.install(items(P['preload']), ent)
    return {lab: [p.evicted for p in t.plan(items(P['first'][lab])) if p.evicted] for lab in ('A', 'B')}


def audit(addon_dir: Path) -> dict:
    a2 = CD.read_gz(addon_dir / 'roles_a2' / 'roles_dev.json.gz')['prefixes']
    a3 = CD.read_gz(addon_dir / 'roles_a3' / 'roles_dev.json.gz')['prefixes']
    first = CD.read_gz(FIRST_ROLES / 'roles_dev.json.gz')['prefixes']
    ext = CD.read_gz(EXT_ROLES / 'roles_dev.json.gz')['prefixes']
    sets = {k: fact_sets(v) for k, v in dict(a2=a2, a3=a3, first=first, ext=ext).items()}
    shared = {}
    for x, y in (('a2', 'first'), ('a2', 'ext'), ('a3', 'first'), ('a3', 'ext'), ('a2', 'a3')):
        shared[f'{x}_{y}'] = dict(subjects=len(sets[x][0] & sets[y][0]), keys=len(sets[x][1] & sets[y][1]),
                                  texts=len(sets[x][2] & sets[y][2]))
    checked = first_batch_checked()
    used_all = set().union(*(v['used'] for v in checked.values()))
    prot = {k: [c['nq'] for p in v.values() for c in p['protection']]
            for k, v in dict(a2=a2, a3=a3, first=first, ext=ext).items()}
    b2 = Counter(CD.h('cap1-prot', q) % CD.N_PROT_SLOTS for q in prot['a2'])
    b3 = Counter(CD.h('cap1-prot', q) % CD.N_PROT_SLOTS for q in prot['a3'])
    half_ok = all((CD.h('cap1-prot', c['nq']) % CD.N_PROT_SLOTS, CD.h('cap1-addon-prot', c['nq']) % 2) == a2_bucket(n)
                  for n, p in a2.items() for c in p['protection'])
    first_groups, evict_overlap = {}, {}
    for n, p in a2.items():
        gx = Counter(p['facts'][u]['group'] for u in p['first']['X'])
        gy = Counter(p['facts'][u]['group'] for u in p['first']['Y'])
        first_groups[n] = dict(X=dict(sorted(gx.items())), Y=dict(sorted(gy.items())))
        ev = eviction_lists(p)
        evict_overlap[n] = len(set(ev['A']) & set(ev['B']))
    public_same = {k: CD.sha(addon_dir / f'roles_{k}' / 'public.json.gz') == CD.sha(FIRST_ROLES / 'public.json.gz')
                   for k in ('a2', 'a3')}
    return dict(
        rule='capacity/addon/PLAN_A23.md section 1', a2_prefixes=sorted(a2), a3_prefixes=sorted(a3),
        shared=shared,
        a2_protection=dict(buckets=sorted(b2), outside_0_7=sum(v for b, v in b2.items() if b >= 8),
                           in_first_batch_checked=len(set(prot['a2']) & used_all),
                           shared_with_first_chosen=len(set(prot['a2']) & set().union(*(v['chosen'] for v in checked.values()))),
                           half_rule_holds=half_ok, repeated=len(prot['a2']) - len(set(prot['a2'])),
                           candidates={n: len(p['protection']) for n, p in sorted(a2.items())},
                           first_batch_checked={g: v['n'] for g, v in checked.items()}),
        a3_protection=dict(buckets=sorted(b3), outside_32_63=sum(v for b, v in b3.items() if b < 32),
                           repeated=len(prot['a3']) - len(set(prot['a3'])),
                           candidates={n: len(p['protection']) for n, p in sorted(a3.items())}),
        protection_shared=dict(a2_a3=len(set(prot['a2']) & set(prot['a3'])),
                               a2_first_checked=len(set(prot['a2']) & used_all),      # A2 draws on the unchecked tail
                               a2_first_chosen=len(set(prot['a2']) & set().union(*(v['chosen'] for v in checked.values()))),
                               a2_ext=len(set(prot['a2']) & set(prot['ext'])),
                               a3_first=len(set(prot['a3']) & set(prot['first'])),
                               a3_ext=len(set(prot['a3']) & set(prot['ext']))),
        a2_first_groups=first_groups, a2_evict_overlap=evict_overlap,
        a3_futures={n: len(p['futures']) for n, p in sorted(a3.items())},
        public_same_as_first_batch=public_same)


def audit_ok(a: dict) -> bool:
    return (all(v == 0 for d in a['shared'].values() for v in d.values())
            and a['a2_protection']['outside_0_7'] == 0 and a['a2_protection']['in_first_batch_checked'] == 0
            and a['a2_protection']['half_rule_holds'] and a['a2_protection']['repeated'] == 0
            and a['a3_protection']['outside_32_63'] == 0 and a['a3_protection']['repeated'] == 0
            and all(v == 0 for v in a['protection_shared'].values())
            and all(g == dict(X={0: 2, 1: 2, 2: 2, 3: 2}, Y={4: 2, 5: 2, 6: 2, 7: 2}) for g in a['a2_first_groups'].values())
            and all(v == 0 for v in a['a2_evict_overlap'].values())
            and all(v == A3_FUTURES for v in a['a3_futures'].values()) and all(a['public_same_as_first_batch'].values()))


def rebuild_first_identical() -> bool:
    """The unchanged builder reproduces the first batch's role file byte for byte."""
    with tempfile.TemporaryDirectory() as tmp:
        CD.build(Path(tmp), [f'dev-{i:02d}' for i in range(8)])
        return CD.sha(Path(tmp) / 'roles_dev.json.gz') == CD.sha(FIRST_ROLES / 'roles_dev.json.gz')


def write_audit(addon_dir: Path, rebuild: bool = True) -> dict:
    a = audit(addon_dir)
    if rebuild:
        a['first_batch_rebuild_identical'] = rebuild_first_identical()
    a['all_ok'] = audit_ok(a) and a.get('first_batch_rebuild_identical', True)
    for k in ('a2', 'a3'):
        mpath = addon_dir / f'roles_{k}' / 'manifest.json'
        m = json.loads(mpath.read_text(encoding='utf-8'))
        m['addon_audit'] = a
        mpath.write_text(json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8',
                         newline='\n')
    return a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('build', 'audit'))
    ap.add_argument('addon_dir')
    a = ap.parse_args(argv)
    d = Path(a.addon_dir)
    if a.command == 'build':
        build_a3(d / 'roles_a3')
        build_a2(d / 'roles_a2')
    res = write_audit(d)
    print(json.dumps({k: v for k, v in res.items() if k not in ('a2_first_groups', 'a2_evict_overlap')},
                     ensure_ascii=False, indent=1)[:4000])
    print('ALL OK' if res['all_ok'] else 'AUDIT FAILED')


if __name__ == '__main__':
    main()
