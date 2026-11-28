"""A4 additions to the MIR learner (mir/addon/PLAN_A4.md §2): a candidate pass without the batch-norm side effect,
memory-based batch-norm recalibration, and digests of parameters and buffers.

mir/mir_core.py is frozen by the miniImageNet confirmation and is imported, not changed.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

MIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MIR))
import mir_core as mc  # noqa: E402


def cand_pass_clean(model, x, y):
    """The authors' `logits_track_pre = model(bx)` in train mode, computed on cloned buffers: the per-sample losses
    are the same as mc.cand_pass (train mode normalises with the batch statistics), the network is not touched."""
    params = {n: p.detach() for n, p in model.named_parameters()}
    bufs = {n: b.detach().clone() for n, b in model.named_buffers()}
    with torch.no_grad():
        out = functional_call(model, (params, bufs), (x,))
    return F.cross_entropy(out, y, reduction='none')


def mir_scores_clean(model, lr, x, y) -> np.ndarray:
    """MIR interference scores (after - before) with neither pass moving the batch-norm running statistics."""
    pre = cand_pass_clean(model, x, y)
    post = mc.virtual_pass(model, lr, x, y)
    return (post - pre).cpu().numpy()


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_recalibrate(model, data, ids, max_batch: int = 500):
    """PLAN_A4 §2.1: reset every batch-norm layer, switch to a cumulative average (momentum None) and forward the
    given memory images (no flips) in train mode without gradients, in near-equal batches of at most max_batch.
    The caller saves and restores the model state around it; momentum and the training flag are restored here."""
    ids = np.asarray(ids, dtype=np.int64)
    bns = bn_layers(model)
    momenta = [m.momentum for m in bns]
    was_training = model.training
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    with torch.no_grad():
        for part in np.array_split(ids, int(np.ceil(len(ids) / max_batch))):
            x, _ = data.batch(part)
            model(x)
    for m, mo in zip(bns, momenta):
        m.momentum = mo
    model.train(was_training)


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        a = t.detach().cpu().contiguous()
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, np.int64).tobytes())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


def param_sha256(model) -> str:
    """All trainable parameters in registration order."""
    return _digest(model.parameters())


def buffer_sha256(model) -> str:
    """All buffers (batch-norm running means, variances and batch counters) in registration order."""
    return _digest(model.buffers())


def param_fingerprint(model) -> float:
    """The double-precision parameter sum stored by mir_run.run_arm (compared with the earlier runs)."""
    return float(sum(p.detach().double().sum().item() for p in model.parameters()))


class IdLog:
    """SHA-256 over a sequence of id arrays (replay ids or candidate pools), one update at a time."""

    def __init__(self):
        self.h = hashlib.sha256()
        self.n = 0

    def add(self, ids):
        self.h.update(np.asarray(ids, dtype=np.int64).tobytes())
        self.n += 1

    def hexdigest(self) -> str:
        return self.h.hexdigest()
