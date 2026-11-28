"""限容量开发前缀补到 32 个：新前缀 dev-24…dev-47 的角色清单（RUN_PLAN_EXT.md §1），只用 CPU。

  python cap_roles_ext.py build data/roles_ext     # 构建并审计，审计结果写入 manifest.json 的 extension 字段
  python cap_roles_ext.py audit data/roles_ext     # 只重做审计

构流直接调用 cap_data.build，与首批是同一份代码（RUN_PLAN.md §1）。唯一的改动是保护题候选池：原规则下第 8–23 桶
已由前瞻方案预留给 dev-08…dev-23，所以新前缀 dev-NN（k = NN − 24）改用第 24 + (k mod 8) 桶中
h('cap1-prot-sub', 问句) mod 3 = ⌊k/8⌋ 的三分之一。桶内排序、主语过滤，以及运行时的筛取规则都不变。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import cap_data as CD  # noqa: E402

FIRST, LAST, SUB = 24, 47, 3
PREFIXES = [f'dev-{i:02d}' for i in range(FIRST, LAST + 1)]
RESERVED_BUCKETS = set(range(8, 24))          # 前瞻方案预留的 dev-08…dev-23 的保护题桶
EXT_BUCKETS = set(range(24, 32))


def ext_bucket(name: str) -> tuple[int, int]:
    role, i = name.split('-')
    k = int(i) - FIRST
    if role != 'dev' or not 0 <= k <= LAST - FIRST:
        raise ValueError(f'{name} is not one of the extension prefixes')
    return FIRST + k % 8, k // 8


def protection_for_ext(name: str, locs: dict, subjects: list[str]):
    """与 cap_data.protection_for 相同，只换候选池。"""
    slot, sub = ext_bucket(name)
    qs = sorted((q for q in locs if CD.h('cap1-prot', q) % CD.N_PROT_SLOTS == slot and CD.h('cap1-prot-sub', q) % SUB == sub),
                key=lambda q: CD.h('cap1-prot-order', name, q))
    pats = [re.compile(r'(?<!\w)' + re.escape(s) + r'(?!\w)') for s in sorted({CD.norm(s) for s in subjects if CD.norm(s)})]
    keep, dropped = [], 0
    for q in qs:
        if any(p.search(q) for p in pats):
            dropped += 1
            continue
        keep.append(dict(nq=q, question=locs[q][0], answer=locs[q][1]))
    return keep, dict(slot=slot, sub=sub, pool=len(qs), mentions_subject=dropped, candidates=len(keep))


def fact_sets(prefixes: dict):
    subs, keys, texts = set(), set(), set()
    for p in prefixes.values():
        for f in p['facts'].values():
            subs.add(f['subject_id'])
            keys.add((f['subject_id'], f['relation_id']))
            texts |= CD.fact_texts(f)
    return subs, keys, texts


def audit(ext_dir: Path, first_dir: Path = HERE / 'data' / 'roles') -> dict:
    new = CD.read_gz(ext_dir / 'roles_dev.json.gz')['prefixes']
    old = CD.read_gz(first_dir / 'roles_dev.json.gz')['prefixes']
    ns, nk, nt = fact_sets(new)
    os_, ok, ot = fact_sets(old)
    prot_new = [c['nq'] for p in new.values() for c in p['protection']]
    prot_old = {c['nq'] for p in old.values() for c in p['protection']}
    buckets = Counter(CD.h('cap1-prot', q) % CD.N_PROT_SLOTS for q in prot_new)
    subs_ok = all((CD.h('cap1-prot', c['nq']) % CD.N_PROT_SLOTS, CD.h('cap1-prot-sub', c['nq']) % SUB) == ext_bucket(n)
                  for n, p in new.items() for c in p['protection'])
    return dict(
        rule='RUN_PLAN_EXT.md section 1', prefixes=sorted(new), first_batch=sorted(old),
        shared_with_first_batch=dict(subjects=len(ns & os_), keys=len(nk & ok), texts=len(nt & ot),
                                     protection=len(set(prot_new) & prot_old)),
        protection_buckets=sorted(buckets), protection_in_reserved_buckets=sum(v for b, v in buckets.items()
                                                                               if b in RESERVED_BUCKETS),
        protection_outside_24_31=sum(v for b, v in buckets.items() if b not in EXT_BUCKETS),
        protection_sub_bucket_rule_holds=subs_ok, protection_repeated=len(prot_new) - len(set(prot_new)),
        protection_candidates={n: len(p['protection']) for n, p in sorted(new.items())},
        public_same_as_first_batch=CD.sha(ext_dir / 'public.json.gz') == CD.sha(first_dir / 'public.json.gz'))


def write_audit(ext_dir: Path) -> dict:
    a = audit(ext_dir)
    mpath = ext_dir / 'manifest.json'
    m = json.loads(mpath.read_text(encoding='utf-8'))
    m['extension'] = a
    mpath.write_text(json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
    return a


def build_ext(out: Path) -> dict:
    orig = CD.protection_for
    CD.protection_for = protection_for_ext          # cap_data.build 在模块全局里查这个名字
    try:
        CD.build(out, PREFIXES)
    finally:
        CD.protection_for = orig
    return write_audit(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('build', 'audit'))
    ap.add_argument('out')
    a = ap.parse_args(argv)
    res = build_ext(Path(a.out)) if a.command == 'build' else write_audit(Path(a.out))
    print(json.dumps({k: v for k, v in res.items() if k != 'protection_candidates'}, ensure_ascii=False, indent=1))
    c = res['protection_candidates']
    print('protection candidates per prefix: min', min(c.values()), 'max', max(c.values()))


if __name__ == '__main__':
    main()
