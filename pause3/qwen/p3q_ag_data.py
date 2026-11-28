"""Pause3 第三轮：AG News 角色清单（任务 B 换为 AG News；BoolQ 沿用 v1 清单，不重建）。

  python -I p3q_ag_data.py build RAW_DIR OUT_DIR TOKENIZER_JSON

RAW_DIR/ag_news/{train,test}-00000-of-00001.parquet 来自 Hugging Face fancyzhx/ag_news@eb185aad（先核对 SHA-256）。
步骤：
  1. 每题按四种轮换排列各渲染一次模板。
  2. 逐题逐排列断言 “ A”“ B”“ C”“ D” 各追加一个 token（362、425、356、422），且前缀不变。
  3. 长度过滤：提示超过 512 token 的题剔除。
  4. 归一化（NFKC、casefold、空白折叠）后连通分组：文本相同，或词级 3-gram Jaccard ≥ 0.4（精确前缀过滤）。
  5. 含官方 test 题的连通分量整体归盲测，其中的训练行删除。
  6. 按稳定组 ID 的 SHA-256 分桶，比例与键同 v1。
输出 OUT_DIR/agnews_items.jsonl 与 manifest.json。官方 test 只用于分组与删除，本阶段不加载。
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p3q_data import DSU, MAX_TOKENS, ROLES, SPLIT_RATIO, norm, sha_file, u01  # noqa: E402

TASK = 'agnews'
REPO, REV = 'fancyzhx/ag_news', 'eb185aade064a813bc0b7f42de02595523103ca4'
PARQUET_SHA = dict(train='fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee',
                   test='71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb')
NAMES = ('World', 'Sports', 'Business', 'Sci/Tech')
LETTERS = ('A', 'B', 'C', 'D')
LETTER_IDS = (362, 425, 356, 422)
AG_TMPL = 'Article: {text}\nQuestion: Which topic is the article about?\n{options}\nAnswer with A, B, C or D.\nAnswer:'
JACCARD3 = 0.4


def options(r: int) -> str:
    """排列 r：字母 j 对应类别 (j + r) mod 4；类别 c 的正确字母是 (c − r) mod 4。"""
    return '\n'.join(f'{LETTERS[j]}. {NAMES[(j + r) % 4]}' for j in range(4))


def render(text: str, r: int) -> str:
    return AG_TMPL.format(text=text, options=options(r))


def correct_letter(label: int, r: int) -> int:
    return (label - r) % 4


def shingles3(text: str) -> frozenset:
    w = norm(text).split(' ')
    return frozenset(' '.join(w[i:i + 3]) for i in range(max(1, len(w) - 2)))


def near_dup_pairs3(texts: list[str], t: float = JACCARD3):
    """词级 3-gram Jaccard ≥ t 的全部文本对（前缀过滤与长度过滤，结果精确）。"""
    sets = [shingles3(x) for x in texts]
    df = Counter(g for s in sets for g in s)
    index = defaultdict(list)
    pairs = []
    for i, s in enumerate(sets):
        toks = sorted(s, key=lambda g: (df[g], g))
        k = len(toks) - math.ceil(t * len(toks)) + 1
        cands = set()
        for g in toks[:k]:
            cands.update(index[g])
        for j in sorted(cands):
            sj = sets[j]
            if t * len(s) <= len(sj) <= len(s) / t:
                inter = len(s & sj)
                if inter / (len(s) + len(sj) - inter) >= t:
                    pairs.append((j, i))
        for g in toks[:k]:
            index[g].append(i)
    return pairs


def read_parquet(raw: Path, expected_sha: dict | None = PARQUET_SHA):
    import pyarrow.parquet as pq
    items, meta = [], {}
    for split in ('train', 'test'):
        p = raw / 'ag_news' / f'{split}-00000-of-00001.parquet'
        got = sha_file(p)
        assert expected_sha is None or got == expected_sha[split], (split, got)
        t = pq.read_table(p)
        names = json.loads(t.schema.metadata[b'huggingface'])['info']['features']['label']['names']
        assert tuple(names) == NAMES, names
        d = t.to_pydict()
        for i, (x, y) in enumerate(zip(d['text'], d['label'])):
            items.append(dict(task=TASK, src=split, src_idx=i, text=x, label=int(y)))
        meta[split] = dict(sha256=got, rows=t.num_rows)
    return items, meta


def check_tokens(items, tok, chunk: int = 4000):
    """逐题逐排列：提示 token 数，并断言四个答案字母各追加一个 token、前缀不变。"""
    for k in range(0, len(items), chunk):
        part = items[k:k + chunk]
        texts = []
        for it in part:
            for r in range(4):
                p = render(it['text'], r)
                texts.append(p)
                texts += [p + ' ' + L for L in LETTERS]
        enc = tok.encode_batch(texts, add_special_tokens=False)
        for n, it in enumerate(part):
            lens = []
            for r in range(4):
                base = enc[n * 20 + r * 5].ids
                for j, cid in enumerate(LETTER_IDS):
                    full = enc[n * 20 + r * 5 + 1 + j].ids
                    assert full[:len(base)] == base and full[len(base):] == [cid], (it['src'], it['src_idx'], r, j)
                lens.append(len(base))
            it['n_tokens'] = max(lens)


def build(raw: Path, out: Path, tok_path: Path, expected_sha: dict | None = PARQUET_SHA):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    out.mkdir(parents=True, exist_ok=True)
    items, pmeta = read_parquet(raw, expected_sha)
    check_tokens(items, tok)
    info = dict(raw_counts=dict(Counter(it['src'] for it in items)),
                raw_labels={s: dict(sorted(Counter(it['label'] for it in items if it['src'] == s).items()))
                            for s in ('train', 'test')})
    long_items = [f"{it['src']}:{it['src_idx']}" for it in items if it['n_tokens'] > MAX_TOKENS]
    info['too_long'] = dict(n=len(long_items), ids=long_items)
    keep = [it for it in items if it['n_tokens'] <= MAX_TOKENS]
    # 连通分组：归一化文本相同，或词级 3-gram Jaccard ≥ 0.4
    dsu = DSU(len(keep))
    uniq = {}
    for i, it in enumerate(keep):
        uniq.setdefault(norm(it['text']), []).append(i)
    for idx in uniq.values():
        for j in idx[1:]:
            dsu.union(idx[0], j)
    texts = list(uniq)
    pairs = near_dup_pairs3(texts)
    for a, b in pairs:
        dsu.union(uniq[texts[a]][0], uniq[texts[b]][0])
    comp = defaultdict(list)
    for i, it in enumerate(keep):
        comp[dsu.find(i)].append(it)
    groups = []
    for mem in comp.values():
        gid = f"{TASK}:" + min(f"{m['src']}:{m['src_idx']:06d}" for m in mem)
        groups.append((gid, mem, any(m['src'] == 'test' for m in mem)))
    info['grouping'] = dict(rule=f'normalized text identical, or word 3-gram Jaccard >= {JACCARD3}',
                            unique_texts=len(uniq), near_duplicate_pairs=len(pairs), groups=len(groups),
                            items_in_multi_item_groups=sum(len(m) for _, m, _ in groups if len(m) > 1),
                            largest=sorted((len(m) for _, m, _ in groups), reverse=True)[:5],
                            blind_groups=sum(b for _, _, b in groups))
    info['train_removed_connected_to_blind'] = sum(1 for _, mem, b in groups if b for m in mem if m['src'] == 'train')
    rows = []
    for gid, mem, is_blind in groups:
        if is_blind:
            half = 'quality' if u01('p3q-blind-half', gid) < 0.5 else 'old'
            rows += [dict(m, group=gid, stage='blind', role=half, sub=None) for m in mem if m['src'] == 'test']
            continue
        stage = 'dev' if u01('p3q-stage', gid) < SPLIT_RATIO else 'confirm'
        x, acc, role = u01('p3q-role', gid), 0.0, ROLES[-1][0]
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
        rows += [dict(m, group=gid, stage=stage, role=role, sub=sub) for m in mem]
    rows.sort(key=lambda r: (r['src'], r['src_idx']))
    for r in rows:
        r['id'] = f"{TASK}:{r['src']}:{r['src_idx']:06d}"
    path = out / f'{TASK}_items.jsonl'
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    cnt = defaultdict(list)
    for r in rows:
        cnt[(r['stage'], r['role'], r['sub'])].append(r)
    info['pools'] = {'/'.join(str(x) for x in k if x is not None): dict(
        items=len(v), groups=len({r['group'] for r in v}), per_class=[sum(r['label'] == c for r in v) for c in range(4)])
        for k, v in sorted(cnt.items(), key=lambda kv: tuple(str(x) for x in kv[0]))}
    info['tokens'] = dict(mean=sum(r['n_tokens'] for r in rows) / len(rows), max=max(r['n_tokens'] for r in rows))
    info['items_sha256'] = sha_file(path)
    man = dict(dataset=dict(repo=REPO, revision=REV, parquet=pmeta), tokenizer_json_sha256=sha_file(tok_path),
               template=AG_TMPL, names=list(NAMES), letters=list(LETTERS), letter_ids=list(LETTER_IDS),
               rotation='arrangement r: letter j shows category (j + r) mod 4; four arrangements per item',
               max_tokens=MAX_TOKENS, roles=dict(ROLES), split_ratio_dev=SPLIT_RATIO, tasks={TASK: info})
    (out / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                       newline='\n')
    print(json.dumps({k: v for k, v in info.items() if k not in ('pools', 'too_long')}, ensure_ascii=False))
    print('too long:', info['too_long']['n'])
    for k, v in info['pools'].items():
        print('  ', k.ljust(22), v)


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[1] != 'build':
        sys.exit(__doc__)
    build(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
