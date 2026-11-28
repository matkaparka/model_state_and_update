"""诊断（不进入判定）：用状态差异明显的“伪孪生”检查 E1 流水线能否测出余量。

伪孪生甲、乙共享第 1–6 步前缀；第 7 步甲连写三次 A、乙连写三次 B（同一公开批，三次各用一个执行器随机位），
其余与 E1 相同。两者公开历史不同，所以这只检验估计量与续程的灵敏度，不是同历史反转。

  python p3m_diag.py --split unit --families 0:16 --futures 8 --lr 0.1 --out runs/diag_pseudo_twins
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3m_core as C  # noqa: E402
import p3m_e1 as E  # noqa: E402


def pseudo_twins(fam, lr, variant):
    th_w = C.warmup(fam, lr, variant)
    th = th_w
    for t in range(1, 7):
        a = C.A if t % 2 == 1 else C.B
        X, y = C.stream_batch(fam, C.PREFIX, t, a)
        th = C.write(th, a, X, y, lr, C.order_bit(fam, C.PREFIX, t), variant)
    twins = []
    for task in (C.A, C.B):
        X7, y7 = C.stream_batch(fam, C.PREFIX, 7, task)
        tw = th
        for j in range(3):
            tw = C.write(tw, task, X7, y7, lr, j % 2, variant)
        twins.append(tw)
    return th_w, th, twins, ['pseudo', 'pseudo']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='unit')
    ap.add_argument('--families', default='0:16')
    ap.add_argument('--futures', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--out', default='runs/diag_pseudo_twins')
    a = ap.parse_args()
    E.build_twins = pseudo_twins                     # 进程内运行：子进程会重新导入模块，替换不会生效
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = C.SPLIT[a.split]
    res = [E.run_family((split, f, a.futures, a.lr, 'order', False)) for f in E.parse_range(a.families)]
    with open(out / 'families.jsonl', 'w', encoding='utf-8', newline='\n') as fh:
        for r in res:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    meta = dict(split=a.split, families=a.families, futures=a.futures, lr=a.lr, variant='order',
                note='diagnostic pseudo twins (different public histories); not part of any verdict')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8', newline='\n')
    E.cmd_analyze(argparse.Namespace(run=a.out, lam=0.001))


if __name__ == '__main__':
    main()
