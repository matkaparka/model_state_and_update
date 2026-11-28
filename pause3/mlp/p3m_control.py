"""手算阳性对照（实验设计 §2）：f(x)=(u⊙v)ᵀx，两状态 v=(0,0)，甲 u=(2,1)，乙 u=(1,2)。

一次写入对所选任务的平方损失 (f-1)²/2 做一步梯度下降（步长 0.1，u、v 同时更新）；收益是两任务平均损失的下降。
分叉、交换、保持、重载四项单测都用这个例子（test_p3m.py）。
"""
from __future__ import annotations

import numpy as np

X_TASK = (np.array([1.0, -0.25]), np.array([-0.25, 1.0]))   # 任务 A、B 的输入，目标均为 1
STEP = 0.1
BASIS = np.eye(2)                                             # 两个无标签基向量（逐锚点读数）
STATES = {'甲': (np.array([2.0, 1.0]), np.zeros(2)), '乙': (np.array([1.0, 2.0]), np.zeros(2))}


def predict(u, v, x):
    return float((u * v) @ x)


def mean_loss(u, v):
    return float(np.mean([(predict(u, v, x) - 1.0) ** 2 / 2 for x in X_TASK]))


def write(u, v, task: int):
    """task 0/1 写 A/B；2 保持。返回新的 (u, v)，原对象不变。"""
    if task == 2:
        return u.copy(), v.copy()
    x = X_TASK[task]
    r = predict(u, v, x) - 1.0
    gu, gv = r * v * x, r * u * x
    return u - STEP * gu, v - STEP * gv


def gain(u, v, task: int) -> float:
    u2, v2 = write(u, v, task)
    return mean_loss(u, v) - mean_loss(u2, v2)


def hidden_readout(u, v):
    """隐藏层 u⊙x 在两个基向量上的激活范数（逐锚点）。"""
    return np.array([np.linalg.norm(u * e) for e in BASIS])


def output_readout(u, v):
    return np.array([predict(u, v, e) for e in BASIS])


def to_bytes(u, v) -> bytes:
    return np.concatenate([u, v]).astype('<f8').tobytes()


def from_bytes(b: bytes):
    a = np.frombuffer(b, dtype='<f8').copy()
    return a[:2], a[2:]
