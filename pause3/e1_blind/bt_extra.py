"""E1 停止判据盲测：方案外的描述量（评分之后运行，不进入 PLAN §8 的读法）。

  python bt_extra.py RUN_DIR

写 RUN_DIR/extra.json：
- 零收益对照下上限的分布，与两项实验真实开发记录上的上限对照；
- 稀有反转条件中，漏抽与未漏抽两种样本各自的上限分布；
- 两个规模上“抽到的前缀里没有反转”时，反转前缀比例的单侧 95% 二项上限 1 − 0.05^(1/n)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bt_score as S  # noqa: E402

REAL_UPPER = dict(mlp=('mlp/runs/e1_dev/analysis.json', 'e1_dev'), qwen=('capacity/runs/cap_dev1/analysis.json', 'cap_dev1'))


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p)) if len(x) else None


def main(argv=None):
    run = Path((argv or sys.argv[1:])[0])
    truth, reps, verd, _, _ = S.load(run)
    out = dict(conditions=[])
    for c in truth['conditions']:
        scale, code = c['scale'], c['code']
        ups, means, miss = [], [], []
        for rep, sha, n_rev, _ in reps[code]:
            v = verd[(code, rep)]
            ups.append(v['UB'] if scale == 'mlp' else v['UB_upper95'])
            means.append(v['upper_mean'] if scale == 'mlp' else v['UB'])     # 每前缀上界的均值
            miss.append(n_rev == 0)
        ups, means, miss = np.array(ups), np.array(means), np.array(miss)
        row = dict(scale=scale, design=c['design'], f=c['f'], target=c['target'],
                   bound_mean=dict(median=q(means, 0.5), p95=q(means, 0.95), max=float(means.max())),
                   upper_all=dict(median=q(ups, 0.5), p95=q(ups, 0.95), max=float(ups.max())),
                   upper_missed=dict(n=int(miss.sum()), median=q(ups[miss], 0.5), p95=q(ups[miss], 0.95),
                                     max=float(ups[miss].max()) if miss.any() else None),
                   upper_hit=dict(n=int((~miss).sum()), min=float(ups[~miss].min()) if (~miss).any() else None,
                                  p05=q(ups[~miss], 0.05)))
        out['conditions'].append(row)
    p3 = HERE.parent
    a = json.loads((p3 / REAL_UPPER['mlp'][0]).read_text(encoding='utf-8'))
    b = json.loads((p3 / REAL_UPPER['qwen'][0]).read_text(encoding='utf-8'))
    c = json.loads((p3 / 'mlp/runs/e1_confirm/analysis.json').read_text(encoding='utf-8'))
    out['real'] = dict(mlp_dev_UB=a['summary']['0.001']['UB'], mlp_confirm_UB=c['summary']['0.001']['UB'],
                       mlp_confirm_bound_mean=c['summary']['0.001']['upper_mean'],
                       qwen_dev_UB_upper95=b['e1']['0.001']['UB_upper95'], qwen_dev_bound_mean=b['e1']['0.001']['UB'])
    out['binomial_upper_reversal_share_if_none_seen'] = {
        str(n): 1 - 0.05 ** (1 / n) for n in (8, 32, 64)}
    (run / 'extra.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                    newline='\n')
    for r in out['conditions']:
        if r['design'] in ('null', 'sym') and r['target'] in (0.0, 0.012):
            print(json.dumps(r, ensure_ascii=False))
    print(json.dumps(out['real']), json.dumps(out['binomial_upper_reversal_share_if_none_seen']))


if __name__ == '__main__':
    main()
