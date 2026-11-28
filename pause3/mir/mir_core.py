"""Learner, memory and update steps for the Pause3 MIR experiment (mir/PLAN.md §2).

Follows the authors' code (optimass/Maximally_Interfered_Retrieval at 35eda78): model.py (reduced ResNet-18, nf=20),
buffer.py (reservoir add, sampling outside the current task) and mir.py retrieve_replay_update (new-batch gradient,
virtual SGD step, candidate losses before and after in train mode, top-k, replay gradient added, one SGD step).

The candidates' "before" pass runs on the real network in train mode, as in the authors' code, so it also moves the
batch-norm running statistics; the "after" pass runs functionally on cloned buffers and leaves the network untouched.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                                          nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """The authors' ResNet(BasicBlock, [2, 2, 2, 2], n_classes, nf, input_size)."""

    def __init__(self, n_classes, nf=20, input_size=(3, 32, 32)):
        super().__init__()
        self.input_size = tuple(input_size)
        self.in_planes = nf
        self.conv1 = conv3x3(input_size[0], nf)
        self.bn1 = nn.BatchNorm2d(nf)
        self.layer1 = self._make(nf, 1)
        self.layer2 = self._make(nf * 2, 2)
        self.layer3 = self._make(nf * 4, 2)
        self.layer4 = self._make(nf * 8, 2)
        last = nf * 8 if input_size[1] in (8, 16, 21, 32, 42) else 640   # hard-coded as in the authors' model.py
        self.linear = nn.Linear(last, n_classes)

    def _make(self, planes, stride):
        layers = []
        for s in (stride, 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x.view(x.size(0), *self.input_size))))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.avg_pool2d(out, 4)
        return self.linear(out.view(out.size(0), -1))


class Memory:
    """The authors' reservoir buffer, holding sample ids (images stay in the dataset tensor)."""

    def __init__(self, size: int):
        self.size = size
        self.slot_id = np.full(size, -1, np.int64)
        self.slot_task = np.full(size, -1, np.int64)
        self.current = 0
        self.n_seen = 0

    def copy(self) -> 'Memory':
        m = Memory(self.size)
        m.slot_id, m.slot_task = self.slot_id.copy(), self.slot_task.copy()
        m.current, m.n_seen = self.current, self.n_seen
        return m

    def add(self, ids, task: int, u) -> list:
        """buffer.add_reservoir. u holds one uniform in [0, 1) per sample of the batch (always drawn, so every arm
        consumes the same numbers). Fill first; then each remaining sample draws j = floor(u * n_seen) with n_seen
        counted before them; j < size overwrites slot j (a later sample of the batch wins). Returns the writes."""
        ids = np.asarray(ids, dtype=np.int64)
        writes = []
        place_left = max(0, self.size - self.current)
        if place_left:
            off = min(place_left, len(ids))
            for k in range(off):
                self.slot_id[self.current + k], self.slot_task[self.current + k] = ids[k], task
                writes.append((self.current + k, int(ids[k])))
            self.current += off
            self.n_seen += off
            if off == len(ids):
                return writes
        rest, ur = ids[place_left:], np.asarray(u, dtype=np.float64)[place_left:]
        for i, j in zip(rest, np.floor(ur * self.n_seen).astype(np.int64)):
            if j < self.size:
                self.slot_id[j], self.slot_task[j] = i, task
                writes.append((int(j), int(i)))
        self.n_seen += len(rest)
        return writes

    def apply(self, writes, task: int, n_batch: int):
        """Replay recorded writes of one batch (for replicas)."""
        for j, i in writes:
            self.slot_id[j], self.slot_task[j] = i, task
        filled = self.current
        self.current = max(self.current, min(self.size, filled + n_batch))
        self.n_seen += n_batch

    def eligible_ids(self, task: int) -> np.ndarray:
        """Ids of filled slots from other tasks, in slot order (buffer.sample with exclude_task)."""
        cur = self.slot_task[:self.current]
        return self.slot_id[:self.current][cur != task]

    def digest(self) -> bytes:
        h = hashlib.sha256()
        for a in (self.slot_id, self.slot_task, np.array([self.current, self.n_seen], np.int64)):
            h.update(a.tobytes())
        return h.digest()


class Data:
    """Images as uint8 tensors on the device; batches converted as in the authors' data.py, (x/255 - 0.5) * 2."""

    def __init__(self, d: dict, device):
        self.device = torch.device(device)
        self.x_train = torch.from_numpy(d['x_train']).to(self.device)
        self.y_train = torch.from_numpy(d['y_train']).to(self.device)
        self.x_test = torch.from_numpy(d['x_test']).to(self.device)
        self.y_test = torch.from_numpy(d['y_test']).to(self.device)
        self.y_train_np, self.y_test_np = d['y_train'], d['y_test']

    @staticmethod
    def _float(x):
        return x.float().div_(255.).sub_(0.5).mul_(2.)

    def batch(self, ids, flips=None):
        idx = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=self.device)
        x = self._float(self.x_train[idx])
        if flips is not None and np.any(flips):
            m = torch.as_tensor(np.asarray(flips, dtype=bool), device=self.device)[:, None, None, None]
            x = torch.where(m, x.flip(-1), x)
        return x, self.y_train[idx]


def get_state(model):
    return [t.detach().clone() for t in model.state_dict().values()]


def set_state(model, state):
    with torch.no_grad():
        for t, s in zip(model.state_dict().values(), state):
            t.copy_(s)


def get_grads(model):
    return [p.grad.detach().clone() for p in model.parameters()]


def set_grads(model, grads):
    for p, g in zip(model.parameters(), grads):
        p.grad = g.clone()


def new_batch_grads(model, x, y):
    """Step 1 of retrieve_replay_update: mean cross-entropy of the incoming batch, gradients left in .grad."""
    model.train()
    for p in model.parameters():
        p.grad = None
    F.cross_entropy(model(x), y).backward()


def cand_pass(model, x, y):
    """The authors' `logits_track_pre = model(bx)`: real network, train mode, no gradient. Returns per-sample losses
    and, as a side effect, moves the batch-norm running statistics."""
    with torch.no_grad():
        return F.cross_entropy(model(x), y, reduction='none')


def virtual_pass(model, lr, x, y):
    """Losses after the virtual step theta - lr * grad(new batch), in train mode on cloned buffers (no side effect)."""
    params = {n: p.detach() - lr * p.grad for n, p in model.named_parameters()}
    bufs = {n: b.detach().clone() for n, b in model.named_buffers()}
    with torch.no_grad():
        out = functional_call(model, (params, bufs), (x,))
    return F.cross_entropy(out, y, reduction='none')


def replay_and_step(model, lr, x=None, y=None):
    """Replay gradient added to the new-batch gradient, then plain SGD (no momentum, no weight decay)."""
    if x is not None:
        F.cross_entropy(model(x), y).backward()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.grad, alpha=-lr)


def mir_scores(model, lr, x, y) -> np.ndarray:
    """MIR interference scores (after - before) for the candidates; the before pass moves BN running statistics."""
    pre = cand_pass(model, x, y)
    post = virtual_pass(model, lr, x, y)
    return (post - pre).cpu().numpy()


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, kind='stable')[:k]


def public_rule(cand_ids, labels, counts, k: int, *, class_rng=None) -> np.ndarray:
    """Round-robin by class, then by replay count and sample id within a class.

    CIFAR-10 uses ascending labels. With a public checkpoint RNG, one permutation of
    the represented classes supplies the order for all rounds at that checkpoint.
    """
    by_class = {}
    for i, c in zip(np.asarray(cand_ids).tolist(), np.asarray(labels).tolist()):
        by_class.setdefault(c, []).append(i)
    for c in by_class:
        by_class[c].sort(key=lambda i: (int(counts[i]), i))
    classes, pos, out = sorted(by_class), {c: 0 for c in by_class}, []
    if class_rng is not None:
        classes = class_rng.permutation(classes).tolist()
    while len(out) < k:
        moved = False
        for c in classes:
            if len(out) < k and pos[c] < len(by_class[c]):
                out.append(by_class[c][pos[c]])
                pos[c] += 1
                moved = True
        if not moved:
            break
    return np.asarray(out, dtype=np.int64)


def evaluate(model, data: Data, test_idx: torch.Tensor, n_classes: int, batch=2500):
    """Eval mode (running statistics). Returns per-class correct counts, per-class totals and the predictions."""
    was_training = model.training
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_idx), batch):
            idx = test_idx[i:i + batch]
            preds.append(model(Data._float(data.x_test[idx])).argmax(1))
    model.train(was_training)
    pred = torch.cat(preds)
    y = data.y_test[test_idx]
    correct = torch.bincount(y[pred == y], minlength=n_classes)
    total = torch.bincount(y, minlength=n_classes)
    return correct.cpu().numpy(), total.cpu().numpy(), pred


def scores_from_counts(correct, total, old_classes, cur_classes) -> dict:
    acc = correct / np.maximum(total, 1)
    old = float(np.mean(acc[old_classes])) if len(old_classes) else float('nan')
    cur = float(np.mean(acc[cur_classes]))
    return dict(old=old, cur=cur, main=(old + cur) / 2)


class Clock:
    """Wall-clock timing of a GPU block: synchronise before starting so that queued work is not counted."""

    def __init__(self, device):
        self.cuda = torch.device(device).type == 'cuda'

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
