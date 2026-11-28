"""限容量知识写入：槽表（RUN_PLAN.md 第 2 节，PLAN.md 第 1 节的执行约定）。

64 个物理槽，8 组 × 8 槽，组 g 占物理槽 8g…8g+7。每槽存键、残差（FP32，各 d 维）、逐键阈值，以及事实 UID、事实键、
规范化答案、组号和逻辑插入序号。表是不可变的：install() 先算好整批的放置再返回一张新表，中途出错时旧表原样不动。

放置规则（plan）：
  1. 同键：同答案去重（不动，保留原年龄）；不同答案就地替换（同一物理槽，新序号），这些位置先保留；
  2. 其余新事实按组：先用空位，再按插入序号从小到大腾旧槽（保留位不腾）；该组拿到的槽按物理号从小到大，
     依批内公开顺序分给本批落在该组的事实；
  3. 新序号依批内公开顺序递增（去重项不取序号）。
路由张量按插入序号从小到大排列：FPEditor 的 flip-max 在精确平局时取下标最大者，也就是最新插入者。
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass

import torch

GROUPS, PER_GROUP = 8, 8
CAP = GROUPS * PER_GROUP
OFF = 2.0                      # a threshold no centred cosine reaches (kt_core.OFF)


@dataclass(frozen=True)
class Meta:
    uid: str
    key: tuple
    answer: str                # normalised answer
    group: int
    seq: int

    def row(self):
        return [self.uid, list(self.key), self.answer, self.group, self.seq]


@dataclass(frozen=True)
class Item:
    """One fact of a batch, in the batch's public order."""
    uid: str
    key: tuple
    answer: str
    group: int


@dataclass(frozen=True)
class Placement:
    uid: str
    kind: str                  # 'new', 'revise' or 'dedup'
    phys: int | None
    evicted: str | None        # uid that left this slot (new: the evicted fact; revise: the old version)
    seq: int | None


class PlanError(RuntimeError):
    pass


class SlotTable:
    def __init__(self, d: int, device='cpu'):
        self.d = int(d)
        self.K = torch.zeros(CAP, self.d, dtype=torch.float32, device=device)
        self.V = torch.zeros(CAP, self.d, dtype=torch.float32, device=device)
        self.T = torch.full((CAP,), OFF, dtype=torch.float32, device=device)
        self.meta: list[Meta | None] = [None] * CAP
        self.next_seq = 0

    # ---- state -------------------------------------------------------------------------------------------------
    def copy(self) -> 'SlotTable':
        t = SlotTable.__new__(SlotTable)
        t.d, t.K, t.V, t.T = self.d, self.K.clone(), self.V.clone(), self.T.clone()
        t.meta, t.next_seq = list(self.meta), self.next_seq
        return t

    def live(self) -> list[int]:
        return [p for p, m in enumerate(self.meta) if m is not None]

    def n_live(self) -> int:
        return len(self.live())

    def uids(self) -> set:
        return {m.uid for m in self.meta if m is not None}

    def slot_of(self, uid: str) -> int | None:
        for p, m in enumerate(self.meta):
            if m is not None and m.uid == uid:
                return p
        return None

    # ---- placement -----------------------------------------------------------------------------------------------
    def plan(self, batch: list[Item]) -> list[Placement]:
        keys = [it.key for it in batch]
        if len(set(keys)) != len(keys):
            raise PlanError('a batch holds two facts with the same key')
        if len({it.uid for it in batch}) != len(batch):
            raise PlanError('a batch holds the same fact twice')
        by_key = {m.key: (p, m) for p, m in enumerate(self.meta) if m is not None}
        kind, phys, evicted = {}, {}, {}
        reserved = set()
        for it in batch:
            self._group_check(it.group)
            if it.key in by_key:
                p, m = by_key[it.key]
                if m.answer == it.answer:
                    kind[it.uid] = 'dedup'
                else:
                    kind[it.uid], phys[it.uid], evicted[it.uid] = 'revise', p, m.uid
                    reserved.add(p)
            else:
                kind[it.uid] = 'new'
        for g in range(GROUPS):
            mine = [it for it in batch if kind[it.uid] == 'new' and it.group == g]
            if not mine:
                continue
            slots = range(g * PER_GROUP, (g + 1) * PER_GROUP)
            free = [p for p in slots if self.meta[p] is None]
            olds = sorted((p for p in slots if self.meta[p] is not None and p not in reserved),
                          key=lambda p: self.meta[p].seq)
            if len(mine) > len(free) + len(olds):
                raise PlanError(f'group {g}: {len(mine)} new facts, {len(free)} free and {len(olds)} evictable slots')
            take = free[:len(mine)]
            out = olds[:len(mine) - len(take)]
            chosen = sorted(take + out)
            for it, p in zip(mine, chosen):
                phys[it.uid] = p
                evicted[it.uid] = self.meta[p].uid if self.meta[p] is not None else None
        res, seq = [], self.next_seq
        for it in batch:
            k = kind[it.uid]
            if k == 'dedup':
                res.append(Placement(it.uid, k, None, None, None))
            else:
                res.append(Placement(it.uid, k, phys[it.uid], evicted[it.uid], seq))
                seq += 1
        return res

    @staticmethod
    def _group_check(g: int) -> int:
        if not 0 <= g < GROUPS:
            raise PlanError(f'group {g} out of range')
        return g

    def install(self, batch: list[Item], entries: dict) -> tuple['SlotTable', list[Placement]]:
        """New table with the batch installed; entries: uid -> (key, value, threshold) for every non-dedup fact."""
        plan = self.plan(batch)
        t = self.copy()
        items = {it.uid: it for it in batch}
        for pl in plan:
            if pl.kind == 'dedup':
                continue
            k, v, th = entries[pl.uid]
            if k.shape[-1] != self.d or v.shape[-1] != self.d:
                raise PlanError('entry width does not match the table')
            t.K[pl.phys] = k.to(t.K.device, torch.float32)
            t.V[pl.phys] = v.to(t.V.device, torch.float32)
            t.T[pl.phys] = float(th)
            it = items[pl.uid]
            t.meta[pl.phys] = Meta(it.uid, tuple(it.key), it.answer, it.group, pl.seq)
        t.next_seq = self.next_seq + sum(1 for pl in plan if pl.kind != 'dedup')
        for p, m in enumerate(t.meta):
            if m is not None and m.group != p // PER_GROUP:
                raise PlanError(f'slot {p} holds a fact of group {m.group}')
        return t, plan

    # ---- routing -------------------------------------------------------------------------------------------------------
    def route(self):
        """(keys, values, thresholds, phys order) of the live slots, ordered by insertion sequence."""
        order = sorted(self.live(), key=lambda p: self.meta[p].seq)
        idx = torch.tensor(order, dtype=torch.long, device=self.K.device)
        return self.K[idx], self.V[idx], self.T[idx], order

    # ---- snapshots -------------------------------------------------------------------------------------------------------
    def to_bytes(self) -> bytes:
        head = json.dumps(dict(d=self.d, next_seq=self.next_seq, meta=[m.row() if m else None for m in self.meta]),
                          ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        body = b''.join(x.detach().float().cpu().contiguous().numpy().tobytes() for x in (self.K, self.V, self.T))
        return struct.pack('<Q', len(head)) + head + body

    @classmethod
    def from_bytes(cls, data: bytes, device='cpu') -> 'SlotTable':
        import numpy as np
        n = struct.unpack('<Q', data[:8])[0]
        head = json.loads(data[8:8 + n].decode('utf-8'))
        t = cls(head['d'], device)
        body = np.frombuffer(data[8 + n:], dtype=np.float32)
        d = t.d
        if body.size != CAP * (2 * d + 1):
            raise ValueError('snapshot body has the wrong size')
        t.K = torch.from_numpy(body[:CAP * d].reshape(CAP, d).copy()).to(device)
        t.V = torch.from_numpy(body[CAP * d:2 * CAP * d].reshape(CAP, d).copy()).to(device)
        t.T = torch.from_numpy(body[2 * CAP * d:].copy()).to(device)
        t.meta = [Meta(r[0], tuple(r[1]), r[2], r[3], r[4]) if r else None for r in head['meta']]
        t.next_seq = head['next_seq']
        return t

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def tensor_bytes(self) -> int:
        return CAP * (2 * self.d + 1) * 4

    def catalog(self) -> list:
        """Public catalog D: per physical slot the fact, group and insertion sequence (no tensors)."""
        return [m.row() if m else None for m in self.meta]


def install_with_retry(table: SlotTable, batch: list[Item], compile_fn, seed: int, tries: int = 2, log=None):
    """Compile then install; a failure leaves `table` untouched and is retried with the same event seed."""
    last = None
    for attempt in range(tries):
        try:
            entries, rec = compile_fn(seed)
            new, plan = table.install(batch, entries)
            return new, plan, entries, rec, attempt
        except PlanError:
            raise
        except Exception as e:                       # noqa: BLE001  (recorded and retried)
            last = e
            if log is not None:
                log(f'install attempt {attempt} failed: {type(e).__name__}: {e}')
    raise RuntimeError(f'install failed after {tries} attempts') from last
