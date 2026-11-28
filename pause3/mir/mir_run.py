"""Pause3 MIR experiment runner (mir/PLAN.md §3–4; mir/PLAN_CONFIRM.md §2–4 for miniImageNet).

Per stream: the ER, ER-C and MIR full streams (shared init, class order, stream order and reservoir decisions), then
the same-history twin forks on the MIR stream. At the start of each forked task the MIR network is copied twice; both
copies follow the recorded stream (new batches, candidate pools, replay ids, reservoir writes) with independent
horizontal flips. At each checkpoint both score the same candidate pool, and each state tries its own pick, the twin's
pick, the public rule and a shared random batch, followed by shared futures.

With `updates` > 1 (miniImageNet: 3 updates per incoming batch, as the authors' script) every update is a full
authors' step with its own retrieval; the decision is the first update of the decision batch, and the window covers
its remaining updates plus `window` new batches. With updates = 1 every step is identical to the CIFAR-10 dev run.

One gzip JSON per stream, written atomically. Confirmation files are validated before reuse.

  python mir_run.py run --config c10 --data DATA_DIR/cifar10.npz --out runs/c10_dev1 --streams 0,5,10
  python mir_run.py run --config mini --data DATA_DIR/mini.npz --out runs/mini_confirm --streams 0,5,10
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mir_confirm  # noqa: E402
import mir_core as mc  # noqa: E402
import mir_data as md  # noqa: E402

CONFIG = dict(set='c10-dev', spec=md.C10, lr=0.1, nf=20, batch=10, replay=10, cand=50, mem=1000, updates=1,
              flip_p=0.5, fork_tasks=[1, 2, 3, 4], ckpts=[150, 450, 750], futures=4, window=10, eval_batch=2500)
CONFIG_MINI = dict(mir_confirm.CONFIRM_CONFIG, spec=md.MINI)
CONFIGS = dict(c10=CONFIG, mini=CONFIG_MINI)
ARMS = ('ER', 'ER-C', 'MIR')


def numerics():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(int(os.environ.get('P3MIR_THREADS', '2')))


def new_model(cfg, device):
    spec = cfg['spec']
    m = mc.ResNet18(spec['n_classes'], cfg['nf'], spec['input_size']).to(device)
    m.train()
    return m


def ms_summary(xs) -> dict:
    a = np.asarray(xs, dtype=np.float64) * 1e3
    return dict(n=int(a.size), mean=float(a.mean()) if a.size else None,
                median=float(np.median(a)) if a.size else None)


def run_arm(cfg, data, order, tasks, stream, arm, device, rec=None) -> dict:
    """One full stream (PLAN §2–3, PLAN_CONFIRM §2). With rec (the MIR base), keeps what the forks need."""
    spec, B, R, C, lr, U = cfg['spec'], cfg['batch'], cfg['replay'], cfg['cand'], cfg['lr'], cfg.get('updates', 1)
    T = len(tasks)
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(spec['n_classes'], cfg['nf'], spec['input_size'])    # initialised on the CPU, then moved
    model.to(device).train()
    mem = mc.Memory(cfg['mem'])
    r_res, r_er, r_cand, r_erc = (md.rng(stream, k) for k in ('reservoir', 'er', 'cand', 'erc'))
    counts = np.zeros(len(data.y_train_np), np.int32)
    clock = mc.Clock(device)
    test_all = torch.arange(len(data.y_test_np), device=data.device)
    acc = np.full((T, T), np.nan)
    sel, fork, last = [], set(cfg['fork_tasks']), max(cfg['ckpts'])
    t_start = clock.now()
    for t in range(T):
        keep = rec is not None and t in fork
        if keep:
            rec['model'][t], rec['mem_start'][t], rec['counts_start'][t] = mc.get_state(model), mem.copy(), counts.copy()
            rec['cand'][t], rec['rep'][t], rec['writes'][t] = [], [], []
        for k in range(order[t].shape[0]):
            ids = order[t][k]
            if keep and k in cfg['ckpts']:
                rec['mem_ckpt'][(t, k)], rec['counts_ckpt'][(t, k)] = mem.copy(), counts.copy()
            x, y = data.batch(ids)
            cands, reps = [], []
            for _ in range(U):
                mc.new_batch_grads(model, x, y)
                cand = rep = None
                if t > 0:
                    el = mem.eligible_ids(t)
                    assert len(el) >= max(C, R), (t, k, len(el))
                    s0 = clock.now()
                    if arm == 'ER':
                        rep = r_er.choice(el, R, replace=False)
                    else:
                        cand = r_cand.choice(el, C, replace=False)
                        xc, yc = data.batch(cand)
                        if arm == 'MIR':
                            rep = cand[mc.top_k(mc.mir_scores(model, lr, xc, yc), R)]
                        else:   # ER-C: the same candidate pass, then R of the C at random
                            mc.cand_pass(model, xc, yc)
                            rep = cand[r_erc.choice(C, R, replace=False)]
                    sel.append(clock.now() - s0)
                    xr, yr = data.batch(rep)
                    mc.replay_and_step(model, lr, xr, yr)
                    counts[rep] += 1
                else:
                    mc.replay_and_step(model, lr)
                cands.append(cand)
                reps.append(rep)
            w = mem.add(ids, t, r_res.random(B))
            if keep and k <= last:
                rec['cand'][t].append(cands)
                rec['rep'][t].append(reps)
                rec['writes'][t].append(w)
        correct, total, _ = mc.evaluate(model, data, test_all, spec['n_classes'], cfg.get('eval_batch', 2500))
        for u, cl in enumerate(tasks):
            acc[t, u] = correct[cl].sum() / total[cl].sum()
    forget = [float(np.max(acc[u:, u]) - acc[T - 1, u]) for u in range(T - 1)]
    return dict(acc_matrix=acc.tolist(), final_acc=float(acc[T - 1].mean()), forgetting=float(np.mean(forget)),
                final_per_class=(correct / total).tolist(), select_ms=ms_summary(sel),
                memory_sha256=mem.digest().hex(), replays=int(counts.sum()),
                param_fingerprint=float(sum(p.detach().double().sum().item() for p in model.parameters())),
                seconds=clock.now() - t_start)


def ranks(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind='stable')] = np.arange(len(a))
    return r


def checkpoint(cfg, data, order, stream, rec, t, j, twins, mems, counts, hist, work, test_idx, old, cur, clock):
    """Decision at batch j of task t (PLAN §4.1 check, §4.2 decision, §4.3 futures; PLAN_CONFIRM §4)."""
    spec, B, R, C, lr, U = cfg['spec'], cfg['batch'], cfg['replay'], cfg['cand'], cfg['lr'], cfg.get('updates', 1)
    nC, eb = spec['n_classes'], cfg.get('eval_batch', 2500)
    ids, cand = order[t][j], np.asarray(rec['cand'][t][j][0], np.int64)   # the first update of the decision batch

    def tail(h, mem, cnt):
        h = h.copy()
        for b in (mem.digest(), cnt.tobytes(), np.asarray(ids, np.int64).tobytes(), cand.tobytes()):
            h.update(b)
        return h.hexdigest()
    ref = hashlib.sha256()
    for k in range(j):
        for c_u, r_u in zip(rec['cand'][t][k], rec['rep'][t][k]):
            for a in (order[t][k], c_u, r_u):
                ref.update(np.asarray(a, np.int64).tobytes())
    h_ref = tail(ref, rec['mem_ckpt'][(t, j)], rec['counts_ckpt'][(t, j)])
    h_tw = [tail(hist[s], mems[s], counts[s]) for s in (0, 1)]
    if not h_tw[0] == h_tw[1] == h_ref:
        raise RuntimeError(f'public record mismatch at task {t} step {j}: {h_tw} vs {h_ref}')

    pre, preds = [], []
    for s in (0, 1):
        c, n, p = mc.evaluate(twins[s], data, test_idx, nC, eb)
        pre.append(mc.scores_from_counts(c, n, old, cur))
        preds.append(p)
    disagree = float((preds[0] != preds[1]).float().mean())

    xin, yin = data.batch(ids)
    xc, yc = data.batch(cand)
    picks, scs, snaps, mir_ms = [], [], [], []
    for s in (0, 1):
        mc.set_state(work, mc.get_state(twins[s]))
        mc.new_batch_grads(work, xin, yin)
        s0 = clock.now()
        sc = mc.mir_scores(work, lr, xc, yc)          # the authors' before pass moves this state's BN statistics
        top = mc.top_k(sc, R)
        mir_ms.append((clock.now() - s0) * 1e3)
        picks.append(cand[top])
        scs.append(sc)
        snaps.append((mc.get_state(work), mc.get_grads(work)))
    s0 = time.perf_counter()
    class_rng = (md.rng(stream, 'ckpt', t, j, 'public-classes')
                 if cfg.get('public_order') == 'checkpoint_permutation' else None)
    pub = mc.public_rule(cand, data.y_train_np[cand], counts[0], R, class_rng=class_rng)
    pub_ms = (time.perf_counter() - s0) * 1e3
    rnd = cand[md.rng(stream, 'ckpt', t, j, 'random').choice(C, R, replace=False)]
    roles = dict(pick0=picks[0], pick1=picks[1], public=pub, random=rnd)
    keys, role_idx = [], {}
    for name, b in roles.items():
        key = tuple(sorted(int(i) for i in b))
        if key not in keys:
            keys.append(key)
        role_idx[name] = keys.index(key)

    post, immediate = {}, {}
    for s in (0, 1):
        for d, key in enumerate(keys):
            mc.set_state(work, snaps[s][0])
            mc.set_grads(work, snaps[s][1])
            xr, yr = data.batch(np.asarray(key, np.int64))
            mc.replay_and_step(work, lr, xr, yr)
            post[(s, d)] = mc.get_state(work)
            c, n, _ = mc.evaluate(work, data, test_idx, nC, eb)
            immediate[(s, d)] = mc.scores_from_counts(c, n, old, cur)

    mem_pre = rec['mem_ckpt'][(t, j)]                   # the decision batch enters the memory after its updates
    mem0 = mem_pre.copy()
    mem0.apply(rec['writes'][t][j], t, B)
    unseen = order[t][j + 1:].reshape(-1)
    window, secondary = {}, {}
    secondary_updates = cfg.get('secondary_updates')
    for f in range(cfg['futures']):
        fr = md.rng(stream, 'future', t, j, f)
        new = fr.choice(unseen, cfg['window'] * B, replace=False).reshape(cfg['window'], B)
        steps = []
        for _ in range(1, U):                           # the decision batch's remaining updates
            c_ids = fr.choice(mem_pre.eligible_ids(t), C, replace=False)
            r_ids = c_ids[fr.choice(C, R, replace=False)]
            steps.append((ids, c_ids, r_ids, fr.random(B + R) < cfg['flip_p']))
        m = mem0.copy()
        for k in range(cfg['window']):
            for _ in range(U):
                el = m.eligible_ids(t)
                assert len(el) >= C, (t, j, f, k, len(el))
                c_ids = fr.choice(el, C, replace=False)
                r_ids = c_ids[fr.choice(C, R, replace=False)]
                fl = fr.random(B + R) < cfg['flip_p']
                steps.append((new[k], c_ids, r_ids, fl))
            m.add(new[k], t, fr.random(B))
        for s in (0, 1):
            for d in range(len(keys)):
                mc.set_state(work, post[(s, d)])
                for followup_update, (nk, c_ids, r_ids, fl) in enumerate(steps, start=1):
                    x, y = data.batch(nk, fl[:B])
                    mc.new_batch_grads(work, x, y)
                    xc2, yc2 = data.batch(c_ids)
                    mc.cand_pass(work, xc2, yc2)
                    xr, yr = data.batch(r_ids, fl[B:])
                    mc.replay_and_step(work, lr, xr, yr)
                    if followup_update == secondary_updates:
                        c, n, _ = mc.evaluate(work, data, test_idx, nC, eb)
                        secondary[(s, d, f)] = mc.scores_from_counts(c, n, old, cur)
                c, n, _ = mc.evaluate(work, data, test_idx, nC, eb)
                window[(s, d, f)] = mc.scores_from_counts(c, n, old, cur)

    p0, p1 = set(picks[0].tolist()), set(picks[1].tolist())
    result = dict(
        task=t, step=j, record_sha256=h_ref, pre=pre, twin_disagreement=disagree,
        twin_main_gap=pre[0]['main'] - pre[1]['main'],
        cand=cand.tolist(), mir_scores=[s.tolist() for s in scs], picks=[p.tolist() for p in picks],
        public=pub.tolist(), random=rnd.tolist(), batches=[list(k) for k in keys], role_index=role_idx,
        jaccard=len(p0 & p1) / len(p0 | p1), identical=p0 == p1,
        spearman=float(np.corrcoef(ranks(scs[0]), ranks(scs[1]))[0, 1]),
        immediate=[[immediate[(s, d)] for d in range(len(keys))] for s in (0, 1)],
        window=[[[window[(s, d, f)] for f in range(cfg['futures'])] for d in range(len(keys))] for s in (0, 1)],
        mir_ms=mir_ms, public_ms=pub_ms, updates_per_branch=1 + (U - 1) + cfg['window'] * U)
    if secondary_updates is not None:
        result[f'after{secondary_updates}'] = [
            [[secondary[s, d, f] for f in range(cfg['futures'])] for d in range(len(keys))] for s in (0, 1)]
    return result


def run_forks(cfg, data, order, tasks, stream, rec, device) -> list:
    B, lr = cfg['batch'], cfg['lr']
    clock = mc.Clock(device)
    work = new_model(cfg, device)
    out, last = [], max(cfg['ckpts'])
    for t in cfg['fork_tasks']:
        old = [c for u in range(t) for c in tasks[u]]
        cur = list(tasks[t])
        test_idx = torch.as_tensor(np.flatnonzero(np.isin(data.y_test_np, old + cur)), device=data.device)
        twins = [new_model(cfg, device), new_model(cfg, device)]
        for m in twins:
            mc.set_state(m, rec['model'][t])
        mems = [rec['mem_start'][t].copy() for _ in range(2)]
        counts = [rec['counts_start'][t].copy() for _ in range(2)]
        hist = [hashlib.sha256(), hashlib.sha256()]
        flip_r = [md.rng(stream, 'twin', t, s) for s in (0, 1)]
        for k in range(last + 1):
            if k in cfg['ckpts']:
                out.append(checkpoint(cfg, data, order, stream, rec, t, k, twins, mems, counts, hist, work, test_idx,
                                      old, cur, clock))
            if k == last:
                break
            ids, cands, reps, w = order[t][k], rec['cand'][t][k], rec['rep'][t][k], rec['writes'][t][k]
            for s in (0, 1):
                for cand, rep in zip(cands, reps):
                    fl = flip_r[s].random(B + len(rep)) < cfg['flip_p']
                    x, y = data.batch(ids, fl[:B])
                    mc.new_batch_grads(twins[s], x, y)
                    xc, yc = data.batch(cand)
                    mc.cand_pass(twins[s], xc, yc)
                    xr, yr = data.batch(rep, fl[B:])
                    mc.replay_and_step(twins[s], lr, xr, yr)
                    counts[s][rep] += 1
                    for a in (ids, cand, rep):
                        hist[s].update(np.asarray(a, np.int64).tobytes())
                mems[s].apply(w, t, B)
    return out


def run_stream(cfg, data, split, i, device) -> dict:
    stream = f"{cfg['set']}-{i}"
    tasks = md.stream_tasks(cfg['spec'], stream)
    order = md.stream_order(cfg['spec'], stream, md.task_train(split['by_class'], tasks), cfg['batch'])
    t0 = time.perf_counter()
    arms = {arm: run_arm(cfg, data, order, tasks, stream, arm, device) for arm in ARMS[:2]}
    rec = dict(model={}, mem_start={}, counts_start={}, cand={}, rep={}, writes={}, mem_ckpt={}, counts_ckpt={})
    arms['MIR'] = run_arm(cfg, data, order, tasks, stream, 'MIR', device, rec)
    t1 = time.perf_counter()
    forks = run_forks(cfg, data, order, tasks, stream, rec, device)
    t2 = time.perf_counter()
    dev = torch.device(device)
    return dict(stream=i, name=stream, init_seed=md.seed_int(stream, 'init'), tasks=tasks,
                config={k: v for k, v in cfg.items() if k != 'spec'} | dict(spec=cfg['spec']['name']),
                arms=arms, forks=forks, seconds=dict(arms=t1 - t0, forks=t2 - t1, total=t2 - t0),
                env=dict(torch=torch.__version__, cuda=torch.version.cuda,
                         device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'))


def write_json_gz(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def cmd_run(a):
    numerics()
    cfg = CONFIGS[a.config]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    provenance = None
    stream_ids = [int(s) for s in a.streams.split(',')]
    if a.config == 'mini':
        if len(set(stream_ids)) != len(stream_ids) or not set(stream_ids) <= set(range(15)):
            raise ValueError('mini confirmation stream IDs must be distinct integers in 0..14')
        data_path = Path(a.data)
        provenance = mir_confirm.confirmation_provenance(data_path.with_name('mini_info.json'), data_path)
    pending = []
    for i in dict.fromkeys(stream_ids):
        path = out / f'stream_{i:02d}.json.gz'
        if path.exists():
            if provenance is not None:
                mir_confirm.validate_stream(mir_confirm.read_stream(path), i, provenance, mir_confirm.CONFIRM_CONFIG)
            print('skip', path.name, flush=True)
        else:
            pending.append((i, path))
    if not pending:
        return
    d = md.load_npz(a.data)
    data = mc.Data(d, a.device)
    split = md.split_by_class(cfg['spec'], d['y_train'])
    for i, path in pending:
        t0 = time.time()
        res = run_stream(cfg, data, split, i, a.device)
        if provenance is not None:
            res['provenance'] = provenance
            mir_confirm.validate_stream(res, i, provenance, mir_confirm.CONFIRM_CONFIG)
        write_json_gz(path, res)
        if provenance is not None:
            print(f'stream {i} complete; {time.time() - t0:.0f} s', flush=True)
        else:
            print(f'stream {i}: MIR {res["arms"]["MIR"]["final_acc"]:.4f} ER {res["arms"]["ER"]["final_acc"]:.4f} '
                  f'ER-C {res["arms"]["ER-C"]["final_acc"]:.4f}; {len(res["forks"])} checkpoints; '
                  f'{time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('run',))
    ap.add_argument('--config', default='c10', choices=sorted(CONFIGS))
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--streams', required=True, help='comma-separated stream indices')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    cmd_run(a)


if __name__ == '__main__':
    main()
