"""自然退化的复算（REPLAY_PLAN.md 第 1 节）：只读 FP-12 D0–D3 的逐题记录，不跑模型。

  python rp_find.py OUT_JSON [--cell corr/off]

同一事实、同一句改写问法：写完那一批的 `cur` 项对比第八批后的 `cov` 项。入选条件：关闭路由答错、写完答对、流内后来没有重写
同一个键、键在全基准只有一个规范答案、写入批次早于第八批。另数全表统一 0.92 修回了哪些、让哪些转错，以及保护面板上的变化。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2EXP = HERE.parents[1] / 'pause2' / 'experiments'
for d in ('self_observation_008', 'reversal_pilot_009', 'key_thresholds_010', 'editor_compare_011',
          'field_prefix_ablation_012'):
    if str(P2EXP / d) not in sys.path:
        sys.path.insert(0, str(P2EXP / d))

RUNS = P2EXP / 'field_prefix_ablation_012' / 'runs' / 'dev_001'
STREAMS = ('D0', 'D1', 'D2', 'D3')
T = 7


def records_dir() -> Path:
    return Path(os.environ.get('RP_RECORDS') or RUNS)


def load_record(name: str, runs: Path | None = None) -> dict:
    with gzip.open((runs or records_dir()) / f'stream_{name}.json.gz', 'rb') as g:
        return json.loads(g.read().decode('utf-8'))


def find(cell: str = 'corr/off', data_dir=None, runs: Path | None = None) -> dict:
    import fp_data
    from so_data import FactIndex, load_edits, norm
    edits, _, _ = load_edits(data_dir or os.environ.get('RV_DATA_DIR') or fp_data.DATA, expect_steps=8)
    index = FactIndex(edits)
    by_uid = {e.uid: e for e in edits}
    streams = fp_data.kt10_streams(data_dir)
    out = dict(cell=cell, streams={}, degraded=[], totals={})
    tot = defaultdict(int)
    for name in STREAMS:
        rec = load_record(name, runs)
        s = streams[name]
        pos = {(c, k, t): i for i, (c, k, t) in enumerate(rec['items'])}
        steps = defaultdict(list)
        for e in s.edits:
            steps[e.key].append(e.step)
        arms = rec['arms']
        none, m, u = arms['none'], arms[f'{cell}:matched'], arms[f'{cell}:uniform:0.92']
        n_elig = kept_flip = 0
        for (c, k, t), i in pos.items():
            if c != 'cur' or t >= T:
                continue
            uid = k.split('|')[0]
            e = by_uid[uid]
            if max(steps[e.key]) > t or e.key in index.multi or len({norm(x.answer) for x in index.by_key[e.key]}) != 1:
                continue
            j = pos.get(('cov', f'{uid}|c', T))
            if j is None or none['ok'][i] == '1' or m['ok'][i] != '1':
                continue
            n_elig += 1
            if m['ok'][j] == '0':
                ent = rec['tables']['uids'].index(uid)
                out['degraded'].append(dict(
                    stream=name, uid=uid, entry=ent, write_step=t, subject=e.subject, relation=e.relation,
                    answer=e.answer, update=e.update, rephrase=e.rephrase, persona=e.personas,
                    write=dict(ok=m['ok'][i], reg=m['reg'][i], own=m['own'][i]),
                    end_matched=dict(ok=m['ok'][j], reg=m['reg'][j], own=m['own'][j]),
                    end_uniform092=dict(ok=u['ok'][j], reg=u['reg'][j], own=u['own'][j]),
                    threshold_corr=rec['thresholds']['corr'][ent]))
            elif u['ok'][j] == '0':
                kept_flip += 1
        loc = [i for i, (c, _, _) in enumerate(rec['items']) if c == 'loc']
        rw = sum(1 for i in loc if m['ok'][i] == '1' and u['ok'][i] == '0')
        wr = sum(1 for i in loc if m['ok'][i] == '0' and u['ok'][i] == '1')
        out['streams'][name] = dict(eligible=n_elig, kept_right_turned_wrong_under_092=kept_flip, protection=len(loc),
                                    protection_right_to_wrong=rw, protection_wrong_to_right=wr,
                                    table_digest_corr=rec['tables']['corr'], n_entries=rec['tables']['n'])
        for k2, v in out['streams'][name].items():
            if isinstance(v, int):
                tot[k2] += v
    out['totals'] = dict(tot, degraded=len(out['degraded']),
                         degraded_repaired_by_092=sum(1 for d in out['degraded'] if d['end_uniform092']['ok'] == '1'))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--cell', default='corr/off')
    a = ap.parse_args(argv)
    res = find(a.cell)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(res['totals'], ensure_ascii=False))
    for d in res['degraded']:
        print(d['stream'], d['entry'], d['subject'], '->', d['answer'], d['end_matched'], d['end_uniform092'])


if __name__ == '__main__':
    main()
