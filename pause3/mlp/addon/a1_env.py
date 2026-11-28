"""A1 environment (mlp/addon/PLAN_A1.md §1–2): the two-head MLP of mlp/p3m_core.py with a variable hidden width, the
four same-history divergence sources (S1, S2, S3, NL), continuations evaluated at several dilution lengths L, the
current readouts and the public-history features.

Random numbers are indexed by event as in p3m_core (SeedSequence([MASTER, purpose, split, family, ...])); the new
splits (31-35) and purposes (9-11) do not overlap the original ones.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p3m_core as C  # noqa: E402

SPLIT = dict(accept=31, dev=32, confirm=33, e2dev=34, nl_accept=35)
P_INIT, P_SUBSET, P_NLBASIS = 9, 10, 11
LS = (0, 2, 4, 8, 16)
EVAL_STEPS = tuple(8 + L for L in LS)
SOURCES = ('S1', 'S2', 'S3', 'NL')
LR = 0.1
COMMON = 2                      # S2 subset owner for draws shared by both twins (warm-up, futures)
DECISION_STEPS = 6              # S3/NL decision write: 6 SGD steps


@dataclass(frozen=True)
class Learner:
    source: str
    width: int = 8

    @property
    def n_param(self) -> int:
        return self.width * C.D_IN + self.width + 2 * self.width + 2

    @property
    def name(self) -> str:
        return f'{self.source}-W{self.width}'


# ---- width-generic learner (identical arithmetic to p3m_core at width 8) ---------------------------------------------
def init_params(g: np.random.Generator, width: int) -> np.ndarray:
    W = g.uniform(-1 / np.sqrt(C.D_IN), 1 / np.sqrt(C.D_IN), (width, C.D_IN))
    c = g.uniform(-1 / np.sqrt(C.D_IN), 1 / np.sqrt(C.D_IN), width)
    a = g.uniform(-1 / np.sqrt(width), 1 / np.sqrt(width), (2, width))
    e = g.uniform(-1 / np.sqrt(width), 1 / np.sqrt(width), 2)
    return np.concatenate([W.ravel(), c, a.ravel(), e])


def unpack(theta, width):
    i = width * C.D_IN
    return (theta[:i].reshape(width, C.D_IN), theta[i:i + width], theta[i + width:i + 3 * width].reshape(2, width),
            theta[i + 3 * width:])


def forward(theta, X, width):
    W, c, a, e = unpack(theta, width)
    h = np.tanh(X @ W.T + c)
    return h, h @ a.T + e


def grad(theta, X, y, task, width):
    W, c, a, e = unpack(theta, width)
    h = np.tanh(X @ W.T + c)
    z = h @ a[task] + e[task]
    r = (C.expit(z) - y) / len(y)
    g_a = np.zeros((2, width))
    g_e = np.zeros(2)
    g_a[task] = r @ h
    g_e[task] = r.sum()
    dpre = (r[:, None] * a[task][None, :]) * (1.0 - h * h)
    return np.concatenate([(dpre.T @ X).ravel(), dpre.sum(0), g_a.ravel(), g_e])


def sgd(theta, task, batches, lr, width):
    th = theta.copy()
    for Xm, ym in batches:
        th = th - lr * grad(th, Xm, ym, task, width)
    return th


def correct(theta, X, y, task, width):
    _, z = forward(theta, X, width)
    return (z[:, task] > 0) == (y > 0.5)


def accuracy(theta, X, y, task, width):
    return float(correct(theta, X, y, task, width).mean())


def evaluate(theta, pan: C.Panels, width) -> dict:
    out = {}
    for task, nm in ((C.A, 'A'), (C.B, 'B')):
        out[f'q_{nm}'] = accuracy(theta, pan.qx[task], pan.qy[task], task, width)
        now_ok = correct(theta, pan.dx[task], pan.dy[task], task, width)
        den = pan.d_den_mask[task]
        num = int((den & ~now_ok).sum())
        out[f'd_{nm}'] = num / max(int(den.sum()), 1)
    return out


# ---- task families -----------------------------------------------------------------------------------------------
@dataclass
class Fam:
    base: C.Family
    source: str
    width: int
    nl_basis: np.ndarray | None = None       # (2, 16) orthonormal e1, e2 for NL

    def __getattr__(self, k):                 # family fields (p, v, anchors, pos_frac, ...)
        if k == 'base':
            raise AttributeError(k)
        return getattr(self.base, k)


def make_fam(split: int, fid: int, lrn: Learner) -> Fam:
    base = C.make_family(split, fid)
    basis = None
    if lrn.source == 'NL':
        g = C.rng(P_NLBASIS, split, fid)
        e1 = C.unit(g.standard_normal(C.D_IN))
        r = g.standard_normal(C.D_IN)
        e2 = C.unit(r - r.dot(e1) * e1)
        basis = np.stack([e1, e2])
    return Fam(base, lrn.source, lrn.width, basis)


def labels(fam: Fam, X, task):
    if fam.nl_basis is None:
        return C.labels(fam.base, X, task)
    u1, u2 = X @ fam.nl_basis[0], X @ fam.nl_basis[1]
    if task == C.A:
        return (u1 * u2 > 0).astype(np.float64)
    return (np.abs(u1) > np.abs(u2)).astype(np.float64)       # the 45-degree rotation of the same XOR


def stream_batch(fam: Fam, stream, step, task):
    X = C.sample_x(fam.base, C.rng(C.PURPOSE['batch'], fam.split, fam.fid, stream, step, task), C.BATCH,
                   fam.pos_frac(step))
    return X, labels(fam, X, task)


def warm_batch(fam: Fam, i, task):
    X = C.sample_x(fam.base, C.rng(C.PURPOSE['warm'], fam.split, fam.fid, C.PREFIX, i, task), C.BATCH, C.WARM_POS)
    return X, labels(fam, X, task)


def make_panels(fam: Fam, stream, theta_warm) -> C.Panels:
    qx, qy, dx, dy, den = [], [], [], [], []
    for task in (C.A, C.B):
        Xq = C.sample_x(fam.base, C.rng(C.PURPOSE['qpanel'], fam.split, fam.fid, stream, task), C.PANEL_N,
                        fam.end_pos())
        Xd = C.sample_x(fam.base, C.rng(C.PURPOSE['dpanel'], fam.split, fam.fid, stream, task), C.PANEL_N, C.WARM_POS)
        yq, yd = labels(fam, Xq, task), labels(fam, Xd, task)
        qx.append(Xq), qy.append(yq), dx.append(Xd), dy.append(yd)
        den.append(correct(theta_warm, Xd, yd, task, fam.width))
    return C.Panels(qx, qy, dx, dy, den)


def feedback(fam: Fam, stream, step, before, after) -> np.ndarray:
    out = np.zeros(4)
    for task in (C.A, C.B):
        X = C.sample_x(fam.base, C.rng(C.PURPOSE['fb'], fam.split, fam.fid, stream, step, task), C.FB_N,
                       fam.pos_frac(step))
        y = labels(fam, X, task)
        out[task] = accuracy(before, X, y, task, fam.width)
        out[2 + task] = accuracy(after, X, y, task, fam.width)
    return out


# ---- writes ------------------------------------------------------------------------------------------------------
def subset_bits(fam: Fam, stream, step, owner) -> np.ndarray:
    """S2: which 16 of the 32 public examples a half-batch write uses (executor-private)."""
    return np.sort(C.rng(P_SUBSET, fam.split, fam.fid, stream, step + 100, owner).permutation(C.BATCH)[:C.MB])


def write(fam: Fam, theta, task, X, y, *, bit=0, subset=None, steps=2, lr=LR):
    """One write action. Standard (steps=2): the two 16-example minibatches in the order of the executor bit, one SGD
    step each. Decision write of S3/NL (steps=6): the same two minibatches alternated three times. Half-batch (S2):
    one SGD step on the given 16-example subset."""
    if subset is not None:
        return sgd(theta, task, [(X[subset], y[subset])], lr, fam.width)
    m1, m2 = (X[:C.MB], y[:C.MB]), (X[C.MB:], y[C.MB:])
    first, second = (m1, m2) if bit == 0 else (m2, m1)
    return sgd(theta, task, [first, second] * (steps // 2), lr, fam.width)


def init_theta(fam: Fam, s: int) -> np.ndarray:
    """S1/S2: the family's initial parameters (the original p3m_core draw at width 8). S3/NL: twin s's own seed."""
    if fam.source in ('S1', 'S2'):
        return fam.base.theta0.copy() if fam.width == C.HID else init_params(C.rng(P_INIT, fam.split, fam.fid, 0),
                                                                             fam.width)
    return init_params(C.rng(P_INIT, fam.split, fam.fid, s), fam.width)


def prefix_write(fam: Fam, theta, task, X, y, step, s):
    """Warm-up (step < 0: index -1-i) and steps 1-7 of twin s."""
    if fam.source == 'S2':
        owner = COMMON if step < 0 else s
        return write(fam, theta, task, X, y, subset=subset_bits(fam, C.PREFIX, step, owner))
    if fam.source == 'S1' and step == 7:
        return write(fam, theta, task, X, y, bit=s)              # the only difference between S1 twins
    return write(fam, theta, task, X, y, bit=C.order_bit(fam.base, C.PREFIX, step))


def future_write(fam: Fam, theta, task, X, y, stream, step, decision=False):
    if fam.source == 'S2':
        return write(fam, theta, task, X, y, subset=subset_bits(fam, stream, step, COMMON))
    steps = DECISION_STEPS if decision and fam.source in ('S3', 'NL') else 2
    return write(fam, theta, task, X, y, bit=C.order_bit(fam.base, stream, step), steps=steps)


# ---- twins, readouts, public features ------------------------------------------------------------------------------
def prefix_actions(fam: Fam) -> dict:
    return {t: (C.A if t % 2 == 1 else C.B) if t < 7 else fam.forced7 for t in range(1, 8)}


def public_digest(fam: Fam, acts: dict) -> str:
    """H_8 (PLAN §2): the initialisation (S1/S2: the parameters; S3/NL: only its specification), priority, width,
    warm-up batches and actions, public batches of steps 1-8, actions of steps 1-7 and the write count. The delayed
    feedback values are state-dependent readings in S2/S3/NL and are not part of H."""
    init = C.to_bytes(fam.base.theta0) if fam.source in ('S1', 'S2') and fam.width == C.HID else \
        f'{fam.source}|uniform-default|W{fam.width}'.encode()
    parts = [b'P3MLP-A1-H', init, C.arr_bytes([fam.p, 8, fam.width])]
    for i in range(C.WARMUP):
        task = C.A if i % 2 == 0 else C.B
        X, y = warm_batch(fam, i, task)
        parts.append(C.arr_bytes(X, y, [task]))
    for t in range(1, 9):
        for task in (C.A, C.B):
            parts.append(C.arr_bytes(*stream_batch(fam, C.PREFIX, t, task)))
        if t < 8:
            parts.append(C.arr_bytes([t, acts[t]]))
    parts.append(C.arr_bytes([7]))
    return C.sha(*parts)


def warmup(fam: Fam, s: int) -> np.ndarray:
    th = init_theta(fam, s)
    for i in range(C.WARMUP):
        task = C.A if i % 2 == 0 else C.B
        X, y = warm_batch(fam, i, task)
        th = prefix_write(fam, th, task, X, y, -1 - i, s)
    return th


def build_twins(fam: Fam) -> dict:
    """Warm-up, steps 1-6 alternating (A first), step 7 forced (family-balanced); returns the two step-8 states,
    their warm-up snapshots, the step-7 feedback and the public-history digests."""
    states, warms, fbs, digests = [], [], [], []
    acts = prefix_actions(fam)
    for s in (0, 1):
        th_w = warmup(fam, s)
        th, fb = th_w, {}
        for t in range(1, 8):
            X, y = stream_batch(fam, C.PREFIX, t, acts[t])
            new = prefix_write(fam, th, acts[t], X, y, t, s)
            fb[t], th = feedback(fam, C.PREFIX, t, th, new), C.from_bytes(C.to_bytes(new))
        states.append(th)
        warms.append(th_w)
        fbs.append(fb)
        digests.append(public_digest(fam, acts))
    return dict(states=states, warms=warms, fbs=fbs, digests=digests)


def readout(fam: Fam, theta, output_only=False) -> np.ndarray:
    """R_t: on the 16 fixed unlabeled anchors, the shared layer's RMS activation and the two heads' logits, each as
    16 order statistics (48 numbers); output-only keeps the 32 logit statistics."""
    h, z = forward(theta, fam.anchors, fam.width)
    rows = ([] if output_only else [np.sqrt((h * h).mean(1))]) + [z[:, C.A], z[:, C.B]]
    return np.concatenate([np.sort(r) for r in rows])


def public_features(fam: Fam) -> np.ndarray:
    """PLAN §6.2: priority, the step-8 public batches' positive rates and their norm mean/variance per input
    dimension, the A and B write counts (identical for both twins)."""
    f = [fam.p]
    for task in (C.A, C.B):
        X, y = stream_batch(fam, C.PREFIX, 8, task)
        n = (X * X).sum(1) / C.D_IN
        f += [y.mean(), n.mean(), n.var()]
    n_a = sum(1 for a in prefix_actions(fam).values() if a == C.A)
    return np.asarray(f + [n_a, 7 - n_a], dtype=np.float64)


# ---- continuations -----------------------------------------------------------------------------------------------
def continuation(fam: Fam, theta, a, k, pan) -> dict:
    """Step 8 action a, then pi0 (A on odd, B on even steps) to step 24; J components at each EVAL_STEPS."""
    st = 1000 + k
    th = theta
    n_w = 7
    out = {}
    if a != C.K:
        X, y = stream_batch(fam, C.PREFIX, 8, a)
        th = future_write(fam, th, a, X, y, st, 8, decision=True)
        n_w += 1
    th = C.from_bytes(C.to_bytes(th))
    out[8] = dict(evaluate(th, pan, fam.width), n_writes=n_w)
    for t in range(9, C.T + 1):
        at = C.A if t % 2 == 1 else C.B
        X, y = stream_batch(fam, st, t, at)
        th = C.from_bytes(C.to_bytes(future_write(fam, th, at, X, y, st, t)))
        n_w += 1
        if t in EVAL_STEPS:
            out[t] = dict(evaluate(th, pan, fam.width), n_writes=n_w)
    return out


def future_digest(fam: Fam, k: int, pan: C.Panels) -> str:
    st = 1000 + k
    parts = [pan.digest().encode(), C.arr_bytes([C.order_bit(fam.base, st, t) for t in range(8, C.T + 1)])]
    if fam.source == 'S2':
        parts.append(C.arr_bytes(*[subset_bits(fam, st, t, COMMON) for t in range(8, C.T + 1)]))
    for t in range(9, C.T + 1):
        parts.append(C.arr_bytes(*stream_batch(fam, st, t, C.A if t % 2 == 1 else C.B)))
    return C.sha(*parts)


def run_family(args) -> dict:
    """E1 rows for every L (p3m_e1 format: G per lambda), plus what E2 needs."""
    split, fid, n_fut, source, width = args
    fam = make_fam(split, fid, Learner(source, width))
    tw = build_twins(fam)
    assert tw['digests'][0] == tw['digests'][1], f'{source} family {fid}: twin public histories differ'
    rows = {L: [] for L in LS}
    imm = np.zeros((2, 3, 2))            # state, action, (dq_A, dq_B) averaged over futures
    end = {L: np.zeros((2, 3, 4)) for L in LS}
    fut = []
    for k in range(n_fut):
        st = 1000 + k
        pans = [make_panels(fam, st, tw['warms'][s]) for s in (0, 1)]
        fut.append(future_digest(fam, k, pans[0]))
        for s in (0, 1):
            pre = evaluate(tw['states'][s], pans[s], width)
            for a in C.ACTIONS:
                res = continuation(fam, tw['states'][s], a, k, pans[s])
                imm[s, a] += np.array([res[8]['q_A'] - pre['q_A'], res[8]['q_B'] - pre['q_B']]) / n_fut
                for L in LS:
                    ev = res[8 + L]
                    end[L][s, a] += np.array([ev['q_A'], ev['q_B'], ev['d_A'], ev['d_B']]) / n_fut
                    rows[L].append(dict(fid=fid, k=k, s=s, a=a, G={str(l): C.utility(ev, fam.p, ev['n_writes'], l)
                                                                   for l in (0.0, 0.001, 0.002)},
                                        n_writes=ev['n_writes'], **{x: ev[x] for x in ('q_A', 'q_B', 'd_A', 'd_B')}))
    assert len(set(fut)) == n_fut, f'family {fid}: futures are not distinct'
    match = []
    for th in tw['states']:
        sc = []
        for task in (C.A, C.B):
            X = C.sample_x(fam.base, C.rng(C.PURPOSE['match'], split, fid, C.PREFIX, task), C.MATCH_N, fam.end_pos())
            sc.append(accuracy(th, X, labels(fam, X, task), task, width))
        match.append(sc)
    R = [readout(fam, th) for th in tw['states']]
    return dict(fid=fid, split=split, source=source, width=width, p=fam.p, forced7=fam.forced7,
                public_history_sha=tw['digests'][0], future_sha=fut, match_scores=match,
                twin_param_l2=float(np.linalg.norm(tw['states'][0] - tw['states'][1])),
                readout=[r.tolist() for r in R], readout_out=[readout(fam, th, True).tolist() for th in tw['states']],
                readout_l2=float(np.linalg.norm(R[0] - R[1])),
                public=public_features(fam).tolist(), fb_step5=[tw['fbs'][s][5].tolist() for s in (0, 1)],
                immediate=imm.tolist(),
                end={str(L): end[L].tolist() for L in LS}, rows={str(L): rows[L] for L in LS})
