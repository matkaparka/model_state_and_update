"""E1 停止判据盲测：盲法流水线（PLAN.md 第 6 节）。

  python bt_run.py OUT_DIR --plan-sha SHA16 [--reps 2000] [--workers 30] [--smoke]

主进程建总体，先写封存真值 truth.json.gz，再按条件种子抽样。分析进程只收到（不透明编号，轮号，分支得分），
判定逐轮写入 verdicts.jsonl.gz。每轮样本的散列与抽中的反转前缀数在全部判定写完后另存 truth_reps.json.gz。
评分另由 bt_score.py 完成。--smoke 用另一套种子，只检查流程能跑通。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import secrets
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bt_decide  # noqa: E402  只含判定适配器；总体模块 bt_pop 只在主进程的 run() 里导入

BATCH = dict(mlp=25, qwen=200, qwen32=100)
CODE_FILES = ('e1_blind/bt_pop.py', 'e1_blind/bt_decide.py', 'e1_blind/bt_run.py', 'e1_blind/bt_score.py',
              'mlp/p3m_e1.py', 'mlp/p3m_core.py', 'capacity/cap_analysis.py', 'capacity/cap_data.py')


def lf_sha(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def write_gz_json(path: Path, obj) -> None:
    with gzip.open(path, 'wt', encoding='utf-8', newline='\n') as g:
        json.dump(obj, g, ensure_ascii=False)


def run(out: Path, reps: int, workers: int, smoke: bool, plan_sha: str | None, scales=None,
        plan_file: str = 'PLAN.md') -> dict:
    import bt_pop as P                                    # 只在主进程导入
    t0 = time.time()
    scales = tuple(scales or P.DEFAULT_SCALES)
    plan16 = lf_sha([HERE / plan_file])[:16]
    if plan_sha is not None and plan16 != plan_sha:
        raise SystemExit(f'{plan_file} 的散列 {plan16} 与冻结值 {plan_sha} 不同')
    out.mkdir(parents=True, exist_ok=False)               # 不覆盖已有运行
    salt = secrets.token_hex(16)
    src = {s: P.source_G(s) for s in scales}
    pools = {s: P.residual_pool(G) for s, G in src.items()}
    pops = []
    for c in P.conditions(scales):
        pop = P.population(c, src[c['scale']])
        if smoke:
            pop['seed'] = P.cond_seed('smoke|' + pop['key'])
        pop['code'] = hashlib.sha256(f"{salt}|{pop['key']}".encode()).hexdigest()[:12]
        pops.append(pop)
    truth = dict(
        plan_sha16=plan16, smoke=smoke, salt=salt, reps=reps,
        scales={s: dict(**{k: v for k, v in P.SCALES[s].items()}, n_donors=int(src[s].shape[0]),
                        source_futures=int(src[s].shape[-1]), pool_size=int(len(pools[s])),
                        pool_scale=float(np.sqrt(src[s].shape[-1] / (src[s].shape[-1] - 1))),
                        pool_sha16=bt_decide.sample_sha(pools[s]), source_sha16=bt_decide.sample_sha(src[s]))
                for s in scales},
        conditions=[dict(code=p['code'], key=p['key'], scale=p['scale'], design=p['design'], f=p['f'],
                         target=p['target'], seed=p['seed'], m=p['m'], mean_margin=p['mean_margin'],
                         mean_bound=p['mean_bound'], taus=p['taus'], tables=p['tables'].tolist(),
                         weights=p['weights'].tolist(), margins=p['margins'].tolist(), bounds=p['bounds'].tolist())
                    for p in pops])
    write_gz_json(out / 'truth.json.gz', truth)          # 抽样前写定，评分前不读
    order = np.random.default_rng(int(salt[:16], 16)).permutation(len(pops))
    rep_truth = {p['code']: [] for p in pops}
    blind, n_rec = [], 0
    vf = gzip.open(out / 'verdicts.jsonl.gz', 'wt', encoding='utf-8', newline='\n')

    def collect(done):
        nonlocal n_rec
        for fut in done:
            res = fut.result()
            blind.append(bool(res['blind']))
            for r in res['records']:
                vf.write(json.dumps(r) + '\n')
                n_rec += 1

    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            pending = set()
            for i in order:
                pop = pops[i]
                scale, pool = pop['scale'], pools[pop['scale']]
                for b0 in range(0, reps, BATCH[scale]):
                    rr = list(range(b0, min(reps, b0 + BATCH[scale])))
                    arr = []
                    for r in rr:
                        G, rev, m_s = P.draw(pop, pool, r)
                        rep_truth[pop['code']].append([r, bt_decide.sample_sha(G), int(rev.sum()), m_s])
                        arr.append(G)
                    pending.add(ex.submit(bt_decide.analyse_batch, (pop['code'], rr, np.stack(arr))))
                    if len(pending) >= 3 * workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        collect(done)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                collect(done)
    finally:
        vf.close()
    meta = dict(records=n_rec, batches=len(blind), all_workers_blind=all(blind), seconds=round(time.time() - t0, 1))
    (out / 'verdict_meta.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8', newline='\n')
    write_gz_json(out / 'truth_reps.json.gz', rep_truth)  # 全部判定写完后才写
    p3 = HERE.parent
    info = dict(plan_file=plan_file, scales=list(scales), plan_sha16=plan16, code_sha256=lf_sha([p3 / f for f in CODE_FILES]), code_files=list(CODE_FILES),
                smoke=smoke, reps=reps, workers=workers, n_conditions=len(pops), batch=BATCH,
                python=platform.python_version(), numpy=np.__version__, started=time.strftime('%Y-%m-%d %H:%M:%S',
                time.localtime(t0)), **meta)
    (out / 'run.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8', newline='\n')
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--plan-sha', default=None)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=30)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--scales', default='mlp,qwen', help='逗号分隔；默认是 v1 的两个规模')
    ap.add_argument('--plan-file', default='PLAN.md')
    a = ap.parse_args(argv)
    if not a.smoke and a.plan_sha is None:
        raise SystemExit('正式运行须给出 --plan-sha')
    info = run(Path(a.out), a.reps, a.workers, a.smoke, a.plan_sha, a.scales.split(','), a.plan_file)
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
