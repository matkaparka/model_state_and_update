"""A4 runner (mir/addon/PLAN_A4.md): the 2x2 batch-norm factorial (A4a, one stream x one arm per job) and the
multi-step block forks on new Split CIFAR-10 streams (A4b, one stream per job).

The learner, memory, data and the dev/confirmation settings come unchanged from mir_core.py, mir_data.py and mir_run.py
(frozen by the miniImageNet confirmation). One gzip JSON per job, written atomically; an existing result is kept.

  python a4_run.py a4a --dataset c10 --data DATA/cifar10.npz --out RUNS/a4a_c10 --stream 0 --arm ER-BN
  python a4_run.py a4b --data DATA/cifar10.npz --out RUNS/a4b_c10 --stream 0 --mode-file RUNS/a4b_mode.json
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
MIR = HERE.parent
ROOT = MIR.parent.parent              # the research folder locally, the bundle's code/ folder on the host
sys.path.insert(0, str(MIR))
sys.path.insert(0, str(HERE))
import a4_core as ac  # noqa: E402
import mir_core as mc  # noqa: E402
import mir_data as md  # noqa: E402
import mir_run as mr  # noqa: E402

FREEZE = MIR / 'addon_freeze.json'
ARMS = ('ER', 'ER-BN', 'MIR-clean', 'MIR-orig')
RECAL_ARMS = ('ER', 'MIR-clean')
A4A_KEYS = ('set', 'lr', 'nf', 'batch', 'replay', 'cand', 'mem', 'updates', 'eval_batch', 'recal_batch')
A4A = dict(c10=dict(mr.CONFIG, eval_batch=2500, recal_batch=500), mini=dict(mr.CONFIG_MINI, recal_batch=500))
DATA_INFO = dict(c10=MIR / 'runs' / 'c10_dev1' / 'cifar10_info.json',
                 mini=MIR / 'runs' / 'mini_confirm' / 'mini_info.json')
C10_BLOCK = dict(md.C10, tasks=None, n_tasks=5, classes_per_task=2)     # name 'c10': the dev train/valid split
A4B = dict(set='c10-block', spec=C10_BLOCK, lr=0.1, nf=20, batch=10, replay=10, cand=50, mem=1000, updates=1,
           flip_p=0.5, fork_tasks=[1, 2, 3, 4], ckpts=[200, 600], futures=2, block=50, tail=10,
           reads=[1, 10, 50, 60], eval_batch=2500)
B_ARMS = ('own', 'swap', 'public', 'random')


# ---- provenance --------------------------------------------------------------------------------------------------
def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def freeze_record(freeze: Path | None = None) -> dict:
    """Every file listed in the A4 freeze must match the checkout (LF digests); returns the freeze's own digest."""
    raw = (FREEZE if freeze is None else freeze).read_bytes().replace(b'\r\n', b'\n')
    files = json.loads(raw)['files']
    bad = [k for k, v in sorted(files.items()) if not (ROOT / k).is_file() or lf_sha256(ROOT / k) != v]
    if bad:
        raise ValueError(f'A4 freeze does not match the checkout: {bad}')
    return dict(freeze_sha256=hashlib.sha256(raw).hexdigest())


def data_record(dataset: str, d: dict) -> dict:
    """The loaded arrays must equal the arrays of the earlier run (SHA-256 per array; the .npz container itself
    carries write times, so a re-prepared file differs as bytes while its arrays are the same)."""
    info = json.loads(DATA_INFO[dataset].read_text(encoding='utf-8'))
    got = md.digests(d)
    if got != info['arrays']:
        raise ValueError(f'{dataset} arrays differ from the recorded data: {got} vs {info["arrays"]}')
    return dict(data_arrays_sha256=got)


def env_record(device) -> dict:
    dev = torch.device(device)
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu')


def write_json_gz(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json_gz(path: Path) -> dict:
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


# ---- whole streams ------------------------------------------------------------------------------------------------
def acc_summary(acc: np.ndarray) -> dict:
    """Author metrics from the task-accuracy matrix: final average accuracy, forgetting (mean over the first T-1 tasks
    of best-ever minus final) and its two parts."""
    T = acc.shape[0]
    peak = [float(np.max(acc[u:, u])) for u in range(T - 1)]
    end = [float(acc[T - 1, u]) for u in range(T - 1)]
    return dict(acc_matrix=acc.tolist(), final_acc=float(acc[T - 1].mean()),
                forgetting=float(np.mean(np.subtract(peak, end))), peak_old=float(np.mean(peak)),
                end_old=float(np.mean(end)))


def run_arm4(cfg, data, order, tasks, stream, arm, device, rec=None, recal=False) -> dict:
    """One full stream of a PLAN_A4 §2.1 arm. ER and MIR-orig follow mir_run.run_arm's ER and MIR exactly; ER-BN adds
    the MIR candidate pass (same candidate pools) to ER's replays; MIR-clean scores without moving the batch-norm
    statistics. With rec (an A4b base stream), keeps what the twins need."""
    assert arm in ARMS
    spec, B, R, C, lr, U = cfg['spec'], cfg['batch'], cfg['replay'], cfg['cand'], cfg['lr'], cfg.get('updates', 1)
    nC, eb = spec['n_classes'], cfg.get('eval_batch', 2500)
    T = len(tasks)
    torch.manual_seed(md.seed_int(stream, 'init'))
    model = mc.ResNet18(nC, cfg['nf'], spec['input_size'])        # initialised on the CPU, then moved
    model.to(device).train()
    mem = mc.Memory(cfg['mem'])
    r_res, r_er, r_cand = (md.rng(stream, k) for k in ('reservoir', 'er', 'cand'))
    counts = np.zeros(len(data.y_train_np), np.int32)
    clock = mc.Clock(device)
    test_all = torch.arange(len(data.y_test_np), device=data.device)
    acc = np.full((T, T), np.nan)
    acc_rc = np.full((T, T), np.nan) if recal else None
    rep_log, cand_log = ac.IdLog(), ac.IdLog()
    p_sha, b_sha, recal_s = [], [], 0.0
    sel = []
    fork = set(cfg.get('fork_tasks', [])) if rec is not None else set()
    last = max(cfg['ckpts']) if rec is not None else -1
    t_start = clock.now()
    for t in range(T):
        keep = t in fork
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
                    if arm in ('ER', 'ER-BN'):
                        rep = r_er.choice(el, R, replace=False)
                        if arm == 'ER-BN':          # the MIR candidate pool from its own random source
                            cand = r_cand.choice(el, C, replace=False)
                            xc, yc = data.batch(cand)
                            mc.cand_pass(model, xc, yc)
                    else:
                        cand = r_cand.choice(el, C, replace=False)
                        xc, yc = data.batch(cand)
                        sc = (mc.mir_scores(model, lr, xc, yc) if arm == 'MIR-orig'
                              else ac.mir_scores_clean(model, lr, xc, yc))
                        rep = cand[mc.top_k(sc, R)]
                    sel.append(clock.now() - s0)
                    xr, yr = data.batch(rep)
                    mc.replay_and_step(model, lr, xr, yr)
                    counts[rep] += 1
                    rep_log.add(rep)
                    if cand is not None:
                        cand_log.add(cand)
                else:
                    mc.replay_and_step(model, lr)
                cands.append(cand)
                reps.append(rep)
            w = mem.add(ids, t, r_res.random(B))
            if keep and k <= last:
                rec['cand'][t].append(cands)
                rec['rep'][t].append(reps)
                rec['writes'][t].append(w)
        correct, total, _ = mc.evaluate(model, data, test_all, nC, eb)
        for u, cl in enumerate(tasks):
            acc[t, u] = correct[cl].sum() / total[cl].sum()
        p_sha.append(ac.param_sha256(model))
        b_sha.append(ac.buffer_sha256(model))
        if recal:
            r0 = clock.now()
            snap = mc.get_state(model)
            ac.bn_recalibrate(model, data, mem.slot_id[:mem.current], cfg['recal_batch'])
            c2, n2, _ = mc.evaluate(model, data, test_all, nC, eb)
            for u, cl in enumerate(tasks):
                acc_rc[t, u] = c2[cl].sum() / n2[cl].sum()
            final_rc = (c2 / n2).tolist()
            mc.set_state(model, snap)
            recal_s += clock.now() - r0
    out = acc_summary(acc)
    out.update(final_per_class=(correct / total).tolist(), select_ms=mr.ms_summary(sel),
               memory_sha256=mem.digest().hex(), replays=int(counts.sum()),
               param_fingerprint=ac.param_fingerprint(model), param_sha256=p_sha, buffer_sha256=b_sha,
               replay_ids_sha256=rep_log.hexdigest(), replay_updates=rep_log.n,
               cand_ids_sha256=cand_log.hexdigest() if cand_log.n else None, cand_updates=cand_log.n,
               seconds=clock.now() - t_start - recal_s)
    if recal:
        out['recal'] = dict(acc_summary(acc_rc), final_per_class=final_rc, seconds=recal_s,
                            max_batch=cfg['recal_batch'])
    return out


def stream_setup(cfg, data, split, i):
    stream = f"{cfg['set']}-{i}"
    tasks = md.stream_tasks(cfg['spec'], stream)
    order = md.stream_order(cfg['spec'], stream, md.task_train(split['by_class'], tasks), cfg['batch'])
    return stream, tasks, order


def a4a_config_record(cfg) -> dict:
    return dict({k: cfg[k] for k in A4A_KEYS if k in cfg}, spec=cfg['spec']['name'])


def run_a4a(cfg, data, split, i, arm, device) -> dict:
    stream, tasks, order = stream_setup(cfg, data, split, i)
    res = run_arm4(cfg, data, order, tasks, stream, arm, device, recal=arm in RECAL_ARMS)
    return dict(job='a4a', stream=i, name=stream, arm=arm, init_seed=md.seed_int(stream, 'init'), tasks=tasks,
                config=a4a_config_record(cfg), result=res)


# ---- A4b: block forks ---------------------------------------------------------------------------------------------
def block_future(cfg, order, stream, t, j, mem_ckpt, f):
    """PLAN_A4 §3.3: 60 new batches from the task's samples not yet seen at the checkpoint; per step 50 candidates,
    a common random 10 of them, flips for the new batch and the replay, and the reservoir uniforms of the new batch."""
    B, R, C, n = cfg['batch'], cfg['replay'], cfg['cand'], cfg['block'] + cfg['tail']
    fr = md.rng(stream, 'block-future', t, j, f)
    new = fr.choice(order[t][j:].reshape(-1), n * B, replace=False).reshape(n, B)
    m = mem_ckpt.copy()
    steps, h = [], hashlib.sha256()
    for k in range(n):
        el = m.eligible_ids(t)
        assert len(el) >= C, (t, j, f, k, len(el))
        c_ids = fr.choice(el, C, replace=False)
        r_ids = c_ids[fr.choice(C, R, replace=False)]
        fl = fr.random(B + R) < cfg['flip_p']
        u = fr.random(B)
        steps.append((new[k], c_ids, r_ids, fl))
        for a in (new[k], c_ids, r_ids, fl):
            h.update(np.asarray(a, np.int64).tobytes())
        h.update(u.tobytes())
        m.add(new[k], t, u)
    return steps, h.hexdigest()


def run_block(cfg, data, snap, counts0, steps, arm, partner, mode, work, test_idx, old, cur, clock):
    """One 60-step branch from a twin state: PLAN_A4 §3.4. Returns the four reads, the own picks and scoring times."""
    B, R, lr = cfg['batch'], cfg['replay'], cfg['lr']
    nC, eb = cfg['spec']['n_classes'], cfg['eval_batch']
    mc.set_state(work, snap)
    cnt = counts0.copy() if arm == 'public' else None
    labels = data.y_train_np
    picks, ms, reads = [], [], []
    for k, (nk, c_ids, r_ids, fl) in enumerate(steps):
        x, y = data.batch(nk, fl[:B])
        mc.new_batch_grads(work, x, y)
        in_block = k < cfg['block']
        if in_block and arm == 'own':
            xc, yc = data.batch(c_ids)
            s0 = clock.now()
            sc = mc.mir_scores(work, lr, xc, yc) if mode == 'orig' else ac.mir_scores_clean(work, lr, xc, yc)
            rep = c_ids[mc.top_k(sc, R)]
            ms.append((clock.now() - s0) * 1e3)
            picks.append(rep)
        else:
            if mode == 'orig':                     # every branch keeps the authors' candidate pass
                xc, yc = data.batch(c_ids)
                mc.cand_pass(work, xc, yc)
            if not in_block or arm == 'random':
                rep = r_ids
            elif arm == 'swap':
                rep = np.asarray(partner[k], np.int64)
            elif arm == 'public':
                rep = mc.public_rule(c_ids, labels[c_ids], cnt, R)
            else:
                raise ValueError(arm)
        if cnt is not None:
            cnt[rep] += 1
        xr, yr = data.batch(rep, fl[B:])
        mc.replay_and_step(work, lr, xr, yr)
        if k + 1 in cfg['reads']:
            c, n, _ = mc.evaluate(work, data, test_idx, nC, eb)
            reads.append(mc.scores_from_counts(c, n, old, cur))
    return reads, picks, ms


def block_checkpoint(cfg, data, order, stream, rec, t, j, twins, mems, counts, hist, work, test_idx, old, cur, mode,
                     clock):
    nC, eb = cfg['spec']['n_classes'], cfg['eval_batch']
    ids, cand = order[t][j], np.asarray(rec['cand'][t][j][0], np.int64)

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
    t0 = clock.now()
    pre, preds = [], []
    for s in (0, 1):
        c, n, p = mc.evaluate(twins[s], data, test_idx, nC, eb)
        pre.append(mc.scores_from_counts(c, n, old, cur))
        preds.append(p)
    disagree = float((preds[0] != preds[1]).float().mean())
    snaps = [mc.get_state(twins[s]) for s in (0, 1)]
    futures = []
    for f in range(cfg['futures']):
        steps, fsha = block_future(cfg, order, stream, t, j, rec['mem_ckpt'][(t, j)], f)
        scores = {a: [None, None] for a in B_ARMS}
        own_picks, mir_ms = [None, None], []
        for s in (0, 1):
            scores['own'][s], own_picks[s], ms = run_block(cfg, data, snaps[s], counts[s], steps, 'own', None, mode,
                                                           work, test_idx, old, cur, clock)
            mir_ms += ms
        for s in (0, 1):
            for arm in ('swap', 'public', 'random'):
                scores[arm][s], _, _ = run_block(cfg, data, snaps[s], counts[s], steps, arm,
                                                 own_picks[1 - s] if arm == 'swap' else None, mode, work, test_idx,
                                                 old, cur, clock)
        jac = [len(set(a.tolist()) & set(b.tolist())) / len(set(a.tolist()) | set(b.tolist()))
               for a, b in zip(own_picks[0], own_picks[1])]
        futures.append(dict(sha256=fsha, scores=scores, own_picks=[[p.tolist() for p in own_picks[s]] for s in (0, 1)],
                            own_jaccard=jac, own_identical_steps=int(sum(x == 1.0 for x in jac)),
                            mir_ms_mean=float(np.mean(mir_ms))))
    return dict(task=t, step=j, record_sha256=h_ref, pre=pre, twin_disagreement=disagree,
                twin_main_gap=pre[0]['main'] - pre[1]['main'], futures=futures, seconds=clock.now() - t0)


def run_block_forks(cfg, data, order, tasks, stream, rec, mode, device) -> list:
    B, lr = cfg['batch'], cfg['lr']
    assert cfg.get('updates', 1) == 1
    clock = mc.Clock(device)
    work = mr.new_model(cfg, device)
    out, last = [], max(cfg['ckpts'])
    for t in cfg['fork_tasks']:
        old = [c for u in range(t) for c in tasks[u]]
        cur = list(tasks[t])
        test_idx = torch.as_tensor(np.flatnonzero(np.isin(data.y_test_np, old + cur)), device=data.device)
        twins = [mr.new_model(cfg, device), mr.new_model(cfg, device)]
        for m in twins:
            mc.set_state(m, rec['model'][t])
        mems = [rec['mem_start'][t].copy() for _ in range(2)]
        counts = [rec['counts_start'][t].copy() for _ in range(2)]
        hist = [hashlib.sha256(), hashlib.sha256()]
        flip_r = [md.rng(stream, 'twin', t, s) for s in (0, 1)]
        for k in range(last + 1):
            if k in cfg['ckpts']:
                out.append(block_checkpoint(cfg, data, order, stream, rec, t, k, twins, mems, counts, hist, work,
                                            test_idx, old, cur, mode, clock))
            if k == last:
                break
            ids, cands, reps, w = order[t][k], rec['cand'][t][k], rec['rep'][t][k], rec['writes'][t][k]
            for s in (0, 1):
                for cand, rep in zip(cands, reps):
                    fl = flip_r[s].random(B + len(rep)) < cfg['flip_p']
                    x, y = data.batch(ids, fl[:B])
                    mc.new_batch_grads(twins[s], x, y)
                    if mode == 'orig':
                        xc, yc = data.batch(cand)
                        mc.cand_pass(twins[s], xc, yc)
                    xr, yr = data.batch(rep, fl[B:])
                    mc.replay_and_step(twins[s], lr, xr, yr)
                    counts[s][rep] += 1
                    for a in (ids, cand, rep):
                        hist[s].update(np.asarray(a, np.int64).tobytes())
                mems[s].apply(w, t, B)
    return out


def b_config_record(cfg) -> dict:
    return dict({k: v for k, v in cfg.items() if k != 'spec'}, spec=cfg['spec']['name'],
                spec_tasks=cfg['spec']['tasks'], n_tasks=cfg['spec'].get('n_tasks'),
                classes_per_task=cfg['spec'].get('classes_per_task'))


def run_a4b(cfg, data, split, i, mode, device) -> dict:
    assert mode in ('clean', 'orig')
    stream, tasks, order = stream_setup(cfg, data, split, i)
    t0 = time.perf_counter()
    rec = dict(model={}, mem_start={}, counts_start={}, cand={}, rep={}, writes={}, mem_ckpt={}, counts_ckpt={})
    base = run_arm4(cfg, data, order, tasks, stream, 'MIR-clean' if mode == 'clean' else 'MIR-orig', device, rec=rec)
    t1 = time.perf_counter()
    ckpts = run_block_forks(cfg, data, order, tasks, stream, rec, mode, device)
    t2 = time.perf_counter()
    return dict(job='a4b', stream=i, name=stream, init_seed=md.seed_int(stream, 'init'), tasks=tasks,
                config=b_config_record(cfg), mode=mode, base=base, checkpoints=ckpts,
                seconds=dict(base=t1 - t0, forks=t2 - t1, total=t2 - t0))


# ---- jobs ---------------------------------------------------------------------------------------------------------
def job_path(out: Path, job: str, i: int, arm: str | None = None) -> Path:
    return out / (f'{arm}_s{i:02d}.json.gz' if job == 'a4a' else f'stream_{i:02d}.json.gz')


def cmd_a4a(a):
    mr.numerics()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = job_path(out, 'a4a', a.stream, a.arm)
    prov = freeze_record()
    if path.exists():
        old = read_json_gz(path)
        if old.get('provenance', {}).get('freeze_sha256') != prov['freeze_sha256']:
            raise ValueError(f'{path.name} belongs to another freeze')
        print('skip', path.name, flush=True)
        return
    d = md.load_npz(a.data)
    prov.update(data_record(a.dataset, d))
    data = mc.Data(d, a.device)
    cfg = A4A[a.dataset]
    split = md.split_by_class(cfg['spec'], d['y_train'])
    t0 = time.time()
    res = run_a4a(cfg, data, split, a.stream, a.arm, a.device)
    res.update(dataset=a.dataset, provenance=prov, env=env_record(a.device))
    write_json_gz(path, res)
    print(f'a4a {a.dataset} stream {a.stream} {a.arm}: done in {time.time() - t0:.0f} s', flush=True)


def cmd_a4b(a):
    mr.numerics()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = job_path(out, 'a4b', a.stream)
    prov = freeze_record()
    mode_raw = Path(a.mode_file).read_bytes()
    mode = json.loads(mode_raw)['mode']
    if path.exists():
        old = read_json_gz(path)
        if old.get('provenance', {}).get('freeze_sha256') != prov['freeze_sha256'] or old.get('mode') != mode:
            raise ValueError(f'{path.name} belongs to another freeze or mode')
        print('skip', path.name, flush=True)
        return
    d = md.load_npz(a.data)
    prov.update(data_record('c10', d), mode_sha256=hashlib.sha256(mode_raw).hexdigest())
    data = mc.Data(d, a.device)
    split = md.split_by_class(A4B['spec'], d['y_train'])
    t0 = time.time()
    res = run_a4b(A4B, data, split, a.stream, mode, a.device)
    res.update(provenance=prov, env=env_record(a.device))
    write_json_gz(path, res)
    print(f'a4b stream {a.stream} ({mode}): done in {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    x = sub.add_parser('a4a')
    x.add_argument('--dataset', required=True, choices=sorted(A4A))
    x.add_argument('--arm', required=True, choices=ARMS)
    y = sub.add_parser('a4b')
    y.add_argument('--mode-file', required=True)
    for p in (x, y):
        p.add_argument('--data', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--stream', type=int, required=True, choices=range(15))
        p.add_argument('--device', default='cuda')
    a = ap.parse_args()
    cmd_a4a(a) if a.cmd == 'a4a' else cmd_a4b(a)


if __name__ == '__main__':
    main()
