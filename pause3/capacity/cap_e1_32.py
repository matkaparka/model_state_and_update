"""限容量补到 32 个前缀后的分析（RUN_PLAN_EXT.md §3），只用 CPU。调用原 cap_analysis.analyze，不改任何统计。

  python cap_e1_32.py runs/cap_dev1 runs/cap_dev2

写两份结果：
- runs/cap_dev32_analysis.json：全部 32 个开发前缀（主分析）；
- runs/cap_dev2/analysis.json：只用 24 个新前缀（次分析）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_analysis as A  # noqa: E402

KEYS = ('LB', 'LB_lower95', 'UB', 'UB_upper95', 'M_hat', 'verdict', 'verified_reversals', 'unsettled', 'best_common')


def summary(res: dict) -> dict:
    e = res['e1']['0.001']
    return dict(prefixes=len(res['prefixes']), eligibility=res['eligibility']['verdict'],
                gain=res['eligibility']['immediate_gain'], d_A=res['eligibility']['d_base_fixed_A'],
                d_B=res['eligibility']['d_base_fixed_B'], e1={k: e[k] for k in KEYS},
                e1_weights={w: dict(UB_upper95=v['UB_upper95'], verdict=v['verdict']) for w, v in res['e1'].items()},
                checks_all_ok=res['checks_all_ok'])


def write(path: Path, res: dict):
    path.write_text(json.dumps(A.jsonable(res), indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')


def main(argv=None):
    first, second = (Path(x) for x in (argv or sys.argv[1:])[:2])
    r1, r2 = A.load(first), A.load(second)
    if set(r1) & set(r2):
        raise SystemExit('the two runs share prefixes')
    both = A.analyze({**r1, **r2}, 10000)
    new = A.analyze(r2, 10000)
    write(first.parent / 'cap_dev32_analysis.json', both)
    write(second / 'analysis.json', new)
    print(json.dumps(A.jsonable(dict(all_32=summary(both), new_24=summary(new))), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
