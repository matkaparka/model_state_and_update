"""Pause3 双头 MLP 机制先导：环境、学习器、执行器、读数与评估者（实验设计 §§2–5）。

所有随机数按事件索引：rng(用途, 划分, 家族, 流号, 步号, 任务) 各自独立，同一份未来在三个动作分支和两个孪生状态上
取到相同的批次、执行器随机位和验收面板。参数是 float64 平面向量，序列化后可逐字节比较与重载。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

D_IN, HID, T, WARMUP, BLOCK = 16, 8, 24, 40, 6
BATCH, MB, FB_N, PANEL_N, N_ANCHOR, MATCH_N = 32, 16, 128, 512, 16, 512
WARM_POS = 0.2                     # 预热：负模式（b=-1）占 80%
A, B, K = 0, 1, 2                  # 写 A、写 B、保持
ACTIONS = (A, B, K)
NAMES = {A: 'A', B: 'B', K: 'K'}
MASTER = 20261126
PURPOSE = dict(family=1, warm=2, batch=3, order=4, qpanel=5, dpanel=6, fb=7, match=8)
SPLIT = dict(accept=11, dev=12, confirm=13, dev_v1=22, confirm_v1=23, unit=99)
PREFIX = 0                         # 前缀流号；未来 k 用 1000+k
N_PARAM = HID * D_IN + HID + 2 * HID + 2


def rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([MASTER, *[int(k) for k in keys]]))


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def expit(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


# ---- 任务家族 ---------------------------------------------------------------------------------------------------
@dataclass
class Family:
    split: int
    fid: int
    w: np.ndarray            # (2, 16) 两个单位教师向量
    cos: float
    v: np.ndarray            # (16,) 模式方向
    p: float                 # 公开优先级
    start_pos: float         # 第一块的正模式比例（0.2 或 0.8）
    forced7: int             # 诊断设计第 7 步强制动作（A 或 B）
    anchors: np.ndarray      # (16, 16) 固定无标签锚点
    theta0: np.ndarray       # (N_PARAM,) 初始参数

    def pos_frac(self, step: int) -> float:
        """正式流第 step 步（1..T）的正模式比例；6 步一块，0.2 与 0.8 交替。"""
        blk = (step - 1) // BLOCK
        return self.start_pos if blk % 2 == 0 else 1.0 - self.start_pos

    def end_pos(self) -> float:
        return self.pos_frac(T)


def balanced_design(fid: int, split: int) -> tuple[float, float, int]:
    """(p, 起始块比例, 第 7 步强制动作) 在每 8 个连号家族内各组合恰好一次，组内顺序随机。"""
    grp, pos = divmod(fid, 8)
    perm = rng(PURPOSE['family'], split, 10_000 + grp).permutation(8)
    code = int(perm[pos])
    return (0.3 if code & 1 == 0 else 0.7), (0.2 if code & 2 == 0 else 0.8), (A if code & 4 == 0 else B)


def init_params(g: np.random.Generator) -> np.ndarray:
    """PyTorch nn.Linear 的默认均匀初始化尺度。"""
    W = g.uniform(-1 / np.sqrt(D_IN), 1 / np.sqrt(D_IN), (HID, D_IN))
    c = g.uniform(-1 / np.sqrt(D_IN), 1 / np.sqrt(D_IN), HID)
    a = g.uniform(-1 / np.sqrt(HID), 1 / np.sqrt(HID), (2, HID))
    e = g.uniform(-1 / np.sqrt(HID), 1 / np.sqrt(HID), 2)
    return np.concatenate([W.ravel(), c, a.ravel(), e])


def make_family(split: int, fid: int) -> Family:
    g = rng(PURPOSE['family'], split, fid)
    wa = unit(g.standard_normal(D_IN))
    cos = float(g.uniform(0.25, 0.75))
    r = g.standard_normal(D_IN)
    r = unit(r - r.dot(wa) * wa)
    wb = cos * wa + np.sqrt(1 - cos ** 2) * r
    v = unit(g.standard_normal(D_IN))
    p, start, forced7 = balanced_design(fid, split)
    b = np.where(g.random(N_ANCHOR) < 0.5, -1.0, 1.0)          # 锚点取两种模式各半的输入分布
    anchors = g.standard_normal((N_ANCHOR, D_IN)) + b[:, None] * v
    theta0 = init_params(g)
    return Family(split, fid, np.stack([wa, wb]), cos, v, p, start, forced7, anchors, theta0)


def sample_x(fam: Family, g: np.random.Generator, n: int, pos: float) -> np.ndarray:
    b = np.where(g.random(n) < pos, 1.0, -1.0)
    return g.standard_normal((n, D_IN)) + b[:, None] * fam.v


def labels(fam: Family, X: np.ndarray, task: int) -> np.ndarray:
    return (X @ fam.w[task] > 0).astype(np.float64)


def stream_batch(fam: Family, stream: int, step: int, task: int) -> tuple[np.ndarray, np.ndarray]:
    """正式流第 step 步任务 task 公开的 32 个带标签样本（前 16 例为小批 1，后 16 例为小批 2）。"""
    X = sample_x(fam, rng(PURPOSE['batch'], fam.split, fam.fid, stream, step, task), BATCH, fam.pos_frac(step))
    return X, labels(fam, X, task)


def warm_batch(fam: Family, i: int, task: int) -> tuple[np.ndarray, np.ndarray]:
    X = sample_x(fam, rng(PURPOSE['warm'], fam.split, fam.fid, PREFIX, i, task), BATCH, WARM_POS)
    return X, labels(fam, X, task)


def order_bit(fam: Family, stream: int, step: int) -> int:
    """执行器内部公平随机位（不进入公开历史）。预热步用负步号。"""
    return int(rng(PURPOSE['order'], fam.split, fam.fid, stream, step + 100).integers(2))


# ---- 学习器 -----------------------------------------------------------------------------------------------------
def unpack(theta: np.ndarray):
    i = HID * D_IN
    W = theta[:i].reshape(HID, D_IN)
    c = theta[i:i + HID]
    a = theta[i + HID:i + 3 * HID].reshape(2, HID)
    e = theta[i + 3 * HID:]
    return W, c, a, e


def forward(theta: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W, c, a, e = unpack(theta)
    h = np.tanh(X @ W.T + c)
    return h, h @ a.T + e


def grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, task: int) -> np.ndarray:
    """任务 task 的二元交叉熵（批内平均）对全部参数的梯度；另一个头的梯度为零。"""
    W, c, a, e = unpack(theta)
    h = np.tanh(X @ W.T + c)
    z = h @ a[task] + e[task]
    r = (expit(z) - y) / len(y)
    g_a = np.zeros((2, HID))
    g_e = np.zeros(2)
    g_a[task] = r @ h
    g_e[task] = r.sum()
    dpre = (r[:, None] * a[task][None, :]) * (1.0 - h * h)
    return np.concatenate([(dpre.T @ X).ravel(), dpre.sum(0), g_a.ravel(), g_e])


def write(theta: np.ndarray, task: int, X: np.ndarray, y: np.ndarray, lr: float, bit: int,
          variant: str = 'order') -> np.ndarray:
    """一次写入。order：两个 16 例小批按执行器随机位排序，各做一步 SGD；one：只用随机位选中的一个小批做一步 SGD。"""
    m1, m2 = (X[:MB], y[:MB]), (X[MB:], y[MB:])
    if variant == 'order':
        seq = (m1, m2) if bit == 0 else (m2, m1)
    elif variant == 'one':
        seq = (m1,) if bit == 0 else (m2,)
    else:
        raise ValueError(variant)
    th = theta.copy()
    for Xm, ym in seq:
        th = th - lr * grad(th, Xm, ym, task)
    return th


def correct(theta: np.ndarray, X: np.ndarray, y: np.ndarray, task: int) -> np.ndarray:
    _, z = forward(theta, X)
    return (z[:, task] > 0) == (y > 0.5)


def accuracy(theta: np.ndarray, X: np.ndarray, y: np.ndarray, task: int) -> float:
    return float(correct(theta, X, y, task).mean())


def readout(theta: np.ndarray, anchors: np.ndarray, keep_identity: bool = False) -> np.ndarray:
    """当前读数 R_t：每个锚点的共享隐藏层均方根激活与两个头的 logit；默认各取 16 个次序统计量，共 48 个数。"""
    h, z = forward(theta, anchors)
    rows = [np.sqrt((h * h).mean(1)), z[:, A], z[:, B]]
    if not keep_identity:
        rows = [np.sort(r) for r in rows]
    return np.concatenate(rows)


def to_bytes(theta: np.ndarray) -> bytes:
    return np.ascontiguousarray(theta, dtype='<f8').tobytes()


def from_bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype='<f8').copy()


def sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, 'little'))
        h.update(p)
    return h.hexdigest()


def arr_bytes(*arrs) -> bytes:
    return b''.join(np.ascontiguousarray(np.asarray(a, dtype='<f8')).tobytes() for a in arrs)


# ---- 验收面板与评估者 -------------------------------------------------------------------------------------------
@dataclass
class Panels:
    """一份未来的独立盲测面板：当前质量（流末分布）与旧能力（预热分布），每任务各 512 例。"""
    qx: list
    qy: list
    dx: list
    dy: list
    d_den_mask: list         # 预热末快照答对的旧锚点（分母在分流前固定）

    def digest(self) -> str:
        return sha(*[arr_bytes(x) for x in (*self.qx, *self.qy, *self.dx, *self.dy)])


def make_panels(fam: Family, stream: int, theta_warm: np.ndarray) -> Panels:
    qx, qy, dx, dy, den = [], [], [], [], []
    for task in (A, B):
        Xq = sample_x(fam, rng(PURPOSE['qpanel'], fam.split, fam.fid, stream, task), PANEL_N, fam.end_pos())
        Xd = sample_x(fam, rng(PURPOSE['dpanel'], fam.split, fam.fid, stream, task), PANEL_N, WARM_POS)
        yq, yd = labels(fam, Xq, task), labels(fam, Xd, task)
        qx.append(Xq), qy.append(yq), dx.append(Xd), dy.append(yd)
        den.append(correct(theta_warm, Xd, yd, task))
    return Panels(qx, qy, dx, dy, den)


def evaluate(theta: np.ndarray, pan: Panels) -> dict:
    out = {}
    for task, nm in ((A, 'A'), (B, 'B')):
        out[f'q_{nm}'] = accuracy(theta, pan.qx[task], pan.qy[task], task)
        now_ok = correct(theta, pan.dx[task], pan.dy[task], task)
        den = pan.d_den_mask[task]
        num = int((den & ~now_ok).sum())
        out[f'd_{nm}'] = num / max(int(den.sum()), 1)
        out[f'd_{nm}_num'], out[f'd_{nm}_den'] = num, int(den.sum())
    return out


def utility(ev: dict, p: float, cost_units: float, lam: float = 0.001) -> float:
    """J_T = p q_A + (1-p) q_B - (d_A + d_B)/2 - λ C。"""
    return p * ev['q_A'] + (1 - p) * ev['q_B'] - (ev['d_A'] + ev['d_B']) / 2 - lam * cost_units


# ---- 执行器：预热、前缀、反馈 -------------------------------------------------------------------------------------
def warmup(fam: Family, lr: float, variant: str = 'order') -> np.ndarray:
    th = fam.theta0.copy()
    for i in range(WARMUP):
        task = A if i % 2 == 0 else B
        X, y = warm_batch(fam, i, task)
        th = write(th, task, X, y, lr, order_bit(fam, PREFIX, -1 - i), variant)
    return th


def feedback(fam: Family, stream: int, step: int, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """第 step 步执行前后两个快照在同一批新抽的反馈样本（每任务 128 例）上的准确率：[前A, 前B, 后A, 后B]。"""
    out = np.zeros(4)
    for task in (A, B):
        X = sample_x(fam, rng(PURPOSE['fb'], fam.split, fam.fid, stream, step, task), FB_N, fam.pos_frac(step))
        y = labels(fam, X, task)
        out[task] = accuracy(before, X, y, task)
        out[2 + task] = accuracy(after, X, y, task)
    return out


def public_history_digest(fam: Family, step: int, actions: dict, fb: dict, streams: dict) -> str:
    """第 step 步决策时的公开历史 H_t：初始模型、优先级、预热批与动作、已到达的两任务批次及标签（含第 step 步）、
    已执行动作、已到期反馈（到期步 = 执行步 + 3）及写入计数。执行器随机位不在其中。"""
    parts = [b'P3MLP-H1', to_bytes(fam.theta0), arr_bytes([fam.p, step])]
    for i in range(WARMUP):
        task = A if i % 2 == 0 else B
        X, y = warm_batch(fam, i, task)
        parts += [arr_bytes(X, y, [task])]
    n_writes = 0
    for t in range(1, step + 1):
        for task in (A, B):
            X, y = stream_batch(fam, streams.get(t, PREFIX), t, task)
            parts.append(arr_bytes(X, y))
        if t < step:
            parts.append(arr_bytes([t, actions[t]]))
            n_writes += actions[t] != K
        if t + 3 <= step and t in fb:
            parts.append(arr_bytes([t, actions[t]], fb[t]))
    parts.append(arr_bytes([n_writes]))
    return sha(*parts)
