"""Pause3 语言阶段的两项语料角色清单（实验设计 §6.1）。

  python -I p3q_data.py build RAW_DIR OUT_DIR TOKENIZER_JSON

RAW_DIR 下有 boolq/BoolQ.zip、wic/WiC_dataset.zip（先核对设计给出的 SHA-256，再从压缩包内直接读取，不依赖解压目录）。
步骤：渲染固定模板 → 逐题断言 “ yes”/“ no” 各追加一个 token（9834、902）且前缀不变 → 长度过滤（提示 > 512 token
记录后剔除）→ 归一化（NFKC、casefold、空白折叠）后连通分组 → 与盲测相连的训练行删除 → 按稳定组 ID 的 SHA-256 分桶。
输出 OUT_DIR/{boolq,wic}_items.jsonl 与 manifest.json。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ZIP_SHA = dict(boolq='853fbe7922f70c59629f06a39e8d9ca440c3d740e760fd3b87a5ddf3dcba2436',
               wic='f1a2fb67d903c5b9b1180f1035d4228f7c0254e8f5f868d556235457046bd4b2')
YES, NO = 9834, 902
MAX_TOKENS = 512
JACCARD = 0.8
SPLIT_RATIO = 2 / 3                       # 开发流 : 确认流 = 2 : 1
ROLES = (('write', 0.55), ('feedback', 0.15), ('probe', 0.05), ('eval', 0.25))

BOOLQ_TMPL = 'Passage: {passage}\nQuestion: {question}\nAnswer yes or no.\nAnswer:'
WIC_TMPL = ('Word: {lemma}\nSentence 1: {s1}\nSentence 2: {s2}\n'
            'Question: Does the marked word have the same meaning in both sentences?\nAnswer yes or no.\nAnswer:')


def norm(s: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def u01(*parts: str) -> float:
    h = hashlib.sha256('\x1f'.join(parts).encode('utf-8')).digest()
    return int.from_bytes(h[:8], 'big') / 2 ** 64


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


# ---- 读取 -------------------------------------------------------------------------------------------------------
def read_boolq(z: zipfile.ZipFile):
    items = []
    for split in ('train', 'val'):
        for i, line in enumerate(z.read(f'BoolQ/{split}.jsonl').decode('utf-8').splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            items.append(dict(task='boolq', src=split, src_idx=i, passage=r['passage'], question=r['question'],
                              label=1 if r['label'] else 0))
    return items


def mark(sentence: str, pos: int) -> str:
    w = sentence.split(' ')
    assert 0 <= pos < len(w), (sentence, pos)
    w[pos] = f'[{w[pos]}]'
    return ' '.join(w)


def read_wic(z: zipfile.ZipFile):
    items = []
    for split in ('train', 'dev', 'test'):
        data = z.read(f'{split}/{split}.data.txt').decode('utf-8').splitlines()
        gold = z.read(f'{split}/{split}.gold.txt').decode('utf-8').splitlines()
        assert len(data) == len(gold), split
        for i, (d, g) in enumerate(zip(data, gold)):
            lemma, pos, idx, s1, s2 = d.split('\t')
            i1, i2 = map(int, idx.split('-'))
            items.append(dict(task='wic', src=split, src_idx=i, lemma=lemma, pos=pos, i1=i1, i2=i2, s1=s1, s2=s2,
                              label=1 if g.strip() == 'T' else 0))
    return items


def render(it: dict, masked: bool = False) -> str:
    if it['task'] == 'boolq':
        return BOOLQ_TMPL.format(passage='' if masked else it['passage'], question=it['question'])
    return WIC_TMPL.format(lemma=it['lemma'], s1=mark(it['s1'], it['i1']),
                           s2='' if masked else mark(it['s2'], it['i2']))


# ---- 分组 -------------------------------------------------------------------------------------------------------
def shingles(text: str, n: int = 5):
    w = norm(text).split(' ')
    if len(w) < n:
        return {tuple(w)}
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def near_duplicate_pairs(texts: list[str], t: float = JACCARD):
    """词级 5-gram Jaccard ≥ t 的全部文本对（前缀过滤，结果精确）。"""
    sets = [shingles(x) for x in texts]
    df = Counter(g for s in sets for g in s)
    order = {g: (c, g) for g, c in df.items()}
    index = defaultdict(list)
    pairs = []
    for i, s in enumerate(sets):
        toks = sorted(s, key=lambda g: order[g])
        k = len(toks) - math.ceil(t * len(toks)) + 1
        cands = set()
        for g in toks[:k]:
            cands.update(index[g])
        for j in cands:
            sj = sets[j]
            if t * len(s) <= len(sj) <= len(s) / t:
                inter = len(s & sj)
                if inter / (len(s) + len(sj) - inter) >= t:
                    pairs.append((j, i))
        for g in toks[:k]:
            index[g].append(i)
    return pairs


def group_boolq(items):
    dsu = DSU(len(items))
    by_q = defaultdict(list)
    for i, it in enumerate(items):
        by_q[norm(it['question'])].append(i)
    for idx in by_q.values():
        for j in idx[1:]:
            dsu.union(idx[0], j)
    uniq, members = {}, defaultdict(list)
    for i, it in enumerate(items):
        k = norm(it['passage'])
        uniq.setdefault(k, len(uniq))
        members[uniq[k]].append(i)
    for idx in members.values():
        for j in idx[1:]:
            dsu.union(idx[0], j)
    texts = [None] * len(uniq)
    for k, u in uniq.items():
        texts[u] = k
    pairs = near_duplicate_pairs(texts)
    for a, b in pairs:
        dsu.union(members[a][0], members[b][0])
    return dsu, dict(unique_passages=len(uniq), near_duplicate_passage_pairs=len(pairs),
                     identical_question_groups=sum(len(v) > 1 for v in by_q.values()))


def group_wic(items, use=None):
    use = set(range(len(items))) if use is None else set(use)
    dsu = DSU(len(items))
    keys = defaultdict(list)
    for i, it in enumerate(items):
        if i not in use:
            continue
        keys[('lemma', norm(it['lemma']))].append(i)
        keys[('sent', norm(it['s1']))].append(i)
        keys[('sent', norm(it['s2']))].append(i)
    for idx in keys.values():
        for j in idx[1:]:
            dsu.union(idx[0], j)
    return dsu


# ---- 主流程 -----------------------------------------------------------------------------------------------------
def build(raw: Path, out: Path, tok_path: Path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    out.mkdir(parents=True, exist_ok=True)
    zips = dict(boolq=raw / 'boolq' / 'BoolQ.zip', wic=raw / 'wic' / 'WiC_dataset.zip')
    man = dict(tokenizer_json_sha256=sha_file(tok_path), template=dict(boolq=BOOLQ_TMPL, wic=WIC_TMPL),
               yes_id=YES, no_id=NO, max_tokens=MAX_TOKENS, jaccard=JACCARD, roles=dict(ROLES),
               split_ratio_dev=SPLIT_RATIO, tasks={})
    for task, zp in zips.items():
        got = sha_file(zp)
        assert got == ZIP_SHA[task], (task, got)
        with zipfile.ZipFile(io.BytesIO(zp.read_bytes())) as z:
            items = read_boolq(z) if task == 'boolq' else read_wic(z)
        blind = 'val' if task == 'boolq' else 'test'
        info = dict(zip_sha256=got, raw_counts=dict(Counter(it['src'] for it in items)))
        # 模板、逐题断言、长度
        long_items = []
        for it in items:
            p = render(it)
            ids = tok.encode(p, add_special_tokens=False).ids
            for cand, cid in ((' yes', YES), (' no', NO)):
                full = tok.encode(p + cand, add_special_tokens=False).ids
                assert full[:len(ids)] == ids and full[len(ids):] == [cid], (task, it['src'], it['src_idx'], cand)
            pm = render(it, masked=True)
            idm = tok.encode(pm, add_special_tokens=False).ids
            assert tok.encode(pm + ' yes', add_special_tokens=False).ids == idm + [YES]
            it.update(prompt=p, prompt_masked=pm, n_tokens=len(ids), n_tokens_masked=len(idm))
            if len(ids) > MAX_TOKENS:
                long_items.append(f"{it['src']}:{it['src_idx']}")
        info['too_long'] = dict(n=len(long_items), by_src=dict(Counter(x.split(':')[0] for x in long_items)),
                                ids=long_items)
        keep = [it for it in items if it['n_tokens'] <= MAX_TOKENS]
        # WiC 的参照数：只按目标词或完整句排除 test 重叠后的原始训练集大小
        if task == 'wic':
            tl = {norm(it['lemma']) for it in items if it['src'] == 'test'}
            ts = {norm(s) for it in items if it['src'] == 'test' for s in (it['s1'], it['s2'])}
            info['train_after_direct_test_overlap'] = sum(
                1 for it in items if it['src'] == 'train' and norm(it['lemma']) not in tl
                and norm(it['s1']) not in ts and norm(it['s2']) not in ts)
            info['dev_direct_overlap_with_train_or_test'] = sum(
                1 for it in items if it['src'] == 'dev' and (
                    norm(it['lemma']) in tl or norm(it['s1']) in ts or norm(it['s2']) in ts))
        # 连通分组（WiC 的官方 dev 留作备用，不参与分组与删除）
        graph = keep if task == 'boolq' else [it for it in keep if it['src'] != 'dev']
        if task == 'boolq':
            dsu, ginfo = group_boolq(graph)
            info.update(ginfo)
        else:
            dsu = group_wic(graph)
        comp = defaultdict(list)
        for i, it in enumerate(graph):
            comp[dsu.find(i)].append(it)
        groups = []
        for mem in comp.values():
            gid = min(f"{m['src']}:{m['src_idx']:05d}" for m in mem)
            srcs = {m['src'] for m in mem}
            groups.append((f'{task}:{gid}', mem, blind in srcs))
        removed = [f"{m['src']}:{m['src_idx']}" for g, mem, b in groups if b for m in mem if m['src'] != blind]
        info['groups'] = dict(n=len(groups), blind=sum(b for _, _, b in groups),
                              train_only=sum(not b for _, _, b in groups),
                              largest=max(len(m) for _, m, _ in groups))
        info['train_removed_connected_to_blind'] = len(removed)
        rows = []
        for gid, mem, is_blind in groups:
            if is_blind:
                half = 'quality' if u01('p3q-blind-half', gid) < 0.5 else 'old'
                for m in mem:
                    if m['src'] == blind:
                        rows.append(dict(m, group=gid, stage='blind', role=half))
                continue
            stage = 'dev' if u01('p3q-stage', gid) < SPLIT_RATIO else 'confirm'
            x, acc = u01('p3q-role', gid), 0.0
            role = ROLES[-1][0]
            for nm, w in ROLES:
                acc += w
                if x < acc:
                    role = nm
                    break
            sub = None
            if role == 'eval':
                sub = 'quality' if u01('p3q-eval-half', gid) < 0.5 else 'old'
                if stage == 'confirm':
                    sub = f"{('E1', 'E2', 'E3')[min(int(u01('p3q-confirm-stage', gid) * 3), 2)]}_{sub}"
            for m in mem:
                rows.append(dict(m, group=gid, stage=stage, role=role, sub=sub))
        if task == 'wic':
            for it in keep:
                if it['src'] == 'dev':
                    rows.append(dict(it, group=f"wic:dev:{it['src_idx']:05d}", stage='spare', role='official_dev'))
        rows.sort(key=lambda r: (r['src'], r['src_idx']))
        for r in rows:
            r['id'] = f"{task}:{r['src']}:{r['src_idx']:05d}"
        with open(out / f'{task}_items.jsonl', 'w', encoding='utf-8', newline='\n') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
        cnt = Counter((r['stage'], r['role'], r.get('sub')) for r in rows)
        info['pools'] = {'/'.join(str(x) for x in k if x is not None): dict(
            items=v, groups=len({r['group'] for r in rows if (r['stage'], r['role'], r.get('sub')) == k}),
            yes=sum(r['label'] for r in rows if (r['stage'], r['role'], r.get('sub')) == k))
            for k, v in sorted(cnt.items(), key=lambda kv: tuple(str(x) for x in kv[0]))}
        info['tokens'] = dict(mean=sum(r['n_tokens'] for r in rows) / len(rows), max=max(r['n_tokens'] for r in rows))
        info['items_sha256'] = sha_file(out / f'{task}_items.jsonl')
        man['tasks'][task] = info
    (out / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                       newline='\n')
    for task, info in man['tasks'].items():
        print(task, json.dumps({k: v for k, v in info.items() if k not in ('too_long', 'pools')}, ensure_ascii=False))
        print('  too long:', info['too_long']['n'], info['too_long']['by_src'])
        for k, v in info['pools'].items():
            print('  ', k.ljust(24), v)


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[1] != 'build':
        sys.exit(__doc__)
    build(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
