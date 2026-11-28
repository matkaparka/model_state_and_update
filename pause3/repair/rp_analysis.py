"""局部修复回放的分析（REPLAY_PLAN.md 第 4 节的判据），只用 CPU。

  python rp_analysis.py RUN_DIR

读 replay_D*.json.gz，写 RUN_DIR/analysis.json：重建与复现、致错机制（竞争槽在哪个解码词元上触发、余弦多少）、各变体对目标、
竞争槽自己的事实、保护面板和其他题的影响，以及按冻结判据的结论。replay_001 记录里的 `text_matched`/`check` 字段算在了未装表的
底座上（代码错误，已改）；这里改用记录下的生成词元离线解码，与 FPGen 的变体文本逐字比对。
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    with gzip.open(path, 'rb') as g:
        return json.loads(g.read().decode('utf-8'))


def analyze(run: Path, tokenizer_path: str) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    out = {}
    for p in sorted(Path(run).glob('replay_*.json.gz')):
        r = load(p)
        name = r['stream']
        keys = r['panel']['keys']
        L = r['localisation']
        t_i = keys.index(f"{r['target']}|c")
        decoded = {}
        for v, toks in (('matched', L['tokens_matched']), ('uniform092', L['tokens_uniform'])):
            txt = tok.decode(toks, skip_special_tokens=True).split('\n', 1)[0].strip()
            decoded[v] = dict(text=txt, equals_variant_text=txt == r['texts'][v][t_i])
        mech = []
        for h in L['hits_matched']:
            if h['entry'] == r['own_entry']:
                continue
            k = h['forward']
            slot = r['slots'][str(h['entry'])]
            mech.append(dict(entry=h['entry'], region=h['region'],
                             input_token=tok.decode(L['tokens_matched'][k - 1:k]) if h['region'] == 'decode' else None,
                             answer_so_far=tok.decode(L['tokens_matched'][:k]) if h['region'] == 'decode' else None,
                             slot_fact=f"{slot['subject']} | {slot['relation']} | {slot['answer']}",
                             slot_write_step=slot['write_step'], max_sim_decode=slot['max_sim_decode'],
                             max_sim_question=slot['max_sim_question'], matched_threshold=slot['matched_threshold']))
        own = r['slots'][str(r['own_entry'])]
        tq = {k: keys.index(x) for k, x in (('rephrase', f"{r['target']}|c"), ('persona', f"{r['target']}|persona"),
                                             ('update', f"{r['target']}|update"))}
        variants = {}
        for v, s in r['summaries'].items():
            row = dict(target=s['target'], target_texts={k: r['texts'][v][i] for k, i in tq.items()},
                       protection=dict(right_to_wrong=s['protection']['right_to_wrong'],
                                       wrong_to_right=s['protection']['wrong_to_right'], n=s['protection']['n']),
                       other=dict(right_to_wrong=s['other_questions']['right_to_wrong'],
                                  wrong_to_right=s['other_questions']['wrong_to_right'], n=s['other_questions']['n']),
                       changed=[dict(key=keys[i], before=r['texts']['matched'][i], after=r['texts'][v][i])
                                for i in (s['protection']['rw_items'] + s['protection']['wr_items']
                                          + s['other_questions']['rw_items'] + s['other_questions']['wr_items'])][:12])
            if 'candidate' in s:
                row['candidate'] = dict(entry=s['candidate']['entry'], before=s['candidate']['before'],
                                        after=s['candidate']['after'], kept=s['candidate']['kept'])
            variants[v] = row
        crit = {}
        for v, row in variants.items():
            if not v.endswith(':092'):
                continue
            crit[v] = dict(repaired=row['target']['rephrase'] == '1', recheck_persona=row['target']['persona'] == '1',
                           persona_wrong_under_matched=variants['matched']['target']['persona'] == '0',
                           canonical_after=row['target']['update'] == '1',
                           competitor_kept=row['candidate']['kept'],
                           protection_lossless=row['protection']['right_to_wrong'] == 0,
                           other_right_to_wrong=row['other']['right_to_wrong'])
            c = crit[v]
            if c['repaired'] and c['recheck_persona'] and c['competitor_kept'] and c['protection_lossless']:
                c['reading'] = 'local repair holds'
            elif c['repaired'] and (not c['competitor_kept'] or not c['protection_lossless']):
                c['reading'] = 'repaired at a cost'
            elif c['repaired']:
                c['reading'] = 'repaired, competitor and protection kept, but the persona re-check failed'
            else:
                c['reading'] = 'not repaired by this slot'
        out[name] = dict(target=r['target'], own_entry=r['own_entry'], own_slot=dict(
            fact=f"{own['subject']} | {own['relation']} | {own['answer']}", write_step=own['write_step'],
            max_sim_question=own['max_sim_question'], matched_threshold=own['matched_threshold']),
            rebuild=r['rebuild_check'], reproduction={k: dict(items=v['items'], ok=v['ok_mismatch'], reg=v['reg_mismatch'],
                                                               own=v['own_mismatch']) for k, v in r['reproduction'].items()},
            gate=dict(passed=r['gate']['pass'], matched_text=r['gate']['matched_text'],
                      uniform_text=r['gate']['uniform_text']),
            localisation_check=decoded, recorded_check_field_invalid=True, mechanism=mech, variants=variants,
            criteria=crit, phase_A_B_matched_identical=r['phase_A_B_matched_identical'],
            seconds=dict(total=r['seconds'], rebuild=r['rebuild']['seconds']))
    return out


def main(argv=None):
    run = Path((argv or sys.argv[1:])[0])
    res = analyze(run, 'E:/research/pause2/models/qwen3_0.6b_base')
    (run / 'analysis.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    for name, r in res.items():
        print(name, r['gate'], r['criteria'])


if __name__ == '__main__':
    main()
