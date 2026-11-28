"""Pause3 Qwen 语言阶段的数据池、按事件索引的抽样、反馈与公开历史散列（实验设计 §6.1–6.3）。

任务 A = BoolQ，任务 B = WiC。每步每任务公开 16 题（两个 8 题小批，各含 4 个 yes），同批内组 ID 不重复；反馈每步每任务
16 题（正负各 8）；探针每任务 8 个固定题；匹配面板每任务 128 题（正负各 64，取自反馈池）。官方盲测（stage=blind）
在本阶段不加载。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = ('boolq', 'wic')
A, B, K = 0, 1, 2
NAMES = {A: 'A', B: 'B', K: 'K'}
MASTER = 20261127
PURPOSE = dict(write=1, warm=2, feedback=3, order=4, init=5)
STAGE_CODE = dict(dev=1, confirm=2, eligibility=3, reload=4, test=9)
MB, PER_MB_YES = 8, 4
FB_N, N_PROBE, N_MATCH = 16, 8, 128


def rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([MASTER, *[int(k) for k in keys]]))


def u01(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big') / 2 ** 64


def sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, 'little'))
        h.update(p)
    return h.hexdigest()


class Pools:
    def __init__(self, roles_dir: Path, stage: str, tokenizer=None, eval_prefix: str | None = None):
        """stage 为 dev 或 confirm。eval_prefix：确认组的评估面板用 'E1'/'E2'/'E3'，开发组为 None。"""
        assert stage in ('dev', 'confirm'), stage
        self.stage = stage
        self.items = {}
        man = json.loads((Path(roles_dir) / 'manifest.json').read_text(encoding='utf-8'))
        self.manifest_sha = hashlib.sha256((Path(roles_dir) / 'manifest.json').read_bytes()
                                           .replace(b'\r\n', b'\n')).hexdigest()
        self.items_sha = {t: man['tasks'][t]['items_sha256'] for t in TASKS}
        for t in TASKS:
            rows = []
            for line in (Path(roles_dir) / f'{t}_items.jsonl').read_text(encoding='utf-8').splitlines():
                r = json.loads(line)
                if r['stage'] != stage:
                    continue                                   # 盲测、备用与另一阶段都不加载
                rows.append(r)
            if tokenizer is not None:
                enc = tokenizer.encode_batch([r['prompt'] for r in rows], add_special_tokens=False)
                encm = tokenizer.encode_batch([r['prompt_masked'] for r in rows], add_special_tokens=False)
                for r, e, em in zip(rows, enc, encm):
                    r['ids'], r['ids_masked'] = e.ids, em.ids
                    assert len(r['ids']) == r['n_tokens'] and len(r['ids_masked']) == r['n_tokens_masked'], r['id']
            self.items[t] = rows
        self.by_role = {}
        for t in TASKS:
            for r in self.items[t]:
                key = (t, r['role'], r.get('sub'))
                self.by_role.setdefault(key, []).append(r)
        for v in self.by_role.values():
            v.sort(key=lambda r: r['id'])
        sub_q = 'quality' if eval_prefix is None else f'{eval_prefix}_quality'
        sub_o = 'old' if eval_prefix is None else f'{eval_prefix}_old'
        self.eval_q = {t: self.by_role[(t, 'eval', sub_q)] for t in TASKS}
        self.eval_d = {t: self.by_role[(t, 'eval', sub_o)] for t in TASKS}
        self.probes = {t: sorted(self.by_role[(t, 'probe', None)], key=lambda r: u01('probe:' + r['id']))[:N_PROBE]
                       for t in TASKS}
        self.match = {}
        for t in TASKS:
            fb = sorted(self.by_role[(t, 'feedback', None)], key=lambda r: u01('match:' + r['id']))
            yes = [r for r in fb if r['label'] == 1][:N_MATCH // 2]
            no = [r for r in fb if r['label'] == 0][:N_MATCH // 2]
            self.match[t] = sorted(yes + no, key=lambda r: r['id'])

    def _balanced(self, pool, g, n_yes, n_no, used=None):
        used = set() if used is None else used
        out = {1: [], 0: []}
        need = {1: n_yes, 0: n_no}
        for i in g.permutation(len(pool)):
            r = pool[i]
            lab = r['label']
            if len(out[lab]) < need[lab] and r['group'] not in used:
                out[lab].append(r)
                used.add(r['group'])
            if all(len(out[k]) == need[k] for k in out):
                break
        assert all(len(out[k]) == need[k] for k in out), 'pool too small for a group-distinct balanced batch'
        return out

    def write_batch(self, task: int, stage_code: int, prefix: int, stream: int, step: int, warm: bool = False):
        """返回两个 8 题小批 [(items), (items)]，各含 4 个 yes、4 个 no，16 题组 ID 互不相同。"""
        t = TASKS[task]
        g = rng(PURPOSE['warm' if warm else 'write'], stage_code, prefix, stream, step, task)
        got = self._balanced(self.by_role[(t, 'write', None)], g, 2 * PER_MB_YES, 2 * PER_MB_YES)
        mbs = []
        for j in range(2):
            mb = got[1][j * PER_MB_YES:(j + 1) * PER_MB_YES] + got[0][j * PER_MB_YES:(j + 1) * PER_MB_YES]
            mbs.append([mb[i] for i in g.permutation(len(mb))])
        return mbs

    def feedback_batch(self, task: int, stage_code: int, prefix: int, stream: int, step: int):
        t = TASKS[task]
        g = rng(PURPOSE['feedback'], stage_code, prefix, stream, step, task)
        got = self._balanced(self.by_role[(t, 'feedback', None)], g, FB_N // 2, FB_N // 2)
        return got[1] + got[0]


def order_bit(stage_code: int, prefix: int, stream: int, step: int) -> int:
    return int(rng(PURPOSE['order'], stage_code, prefix, stream, step + 100).integers(2))


def init_seed(stage_code: int, prefix: int) -> int:
    return int(rng(PURPOSE['init'], stage_code, prefix).integers(2 ** 31 - 1))


def as_minibatches(mbs, masked: bool = False):
    key = 'ids_masked' if masked else 'ids'
    return [([r[key] for r in mb], [r['label'] for r in mb]) for mb in mbs]


def public_history_digest(manifest_sha: str, stage_code: int, prefix: int, step: int, seed: int, p: float,
                          warm_batches: list, stream_batches: dict, actions: dict, feedback: dict) -> str:
    """第 step 步决策时的公开历史：数据清单散列、因子初始化种子、优先级、预热批与动作、第 1..step 步两任务公开批
    （题号与标签）、已执行动作、已到期反馈（执行步+3 ≤ step）及写入计数。执行器随机位不在其中。"""
    parts = [b'P3Q-H1', manifest_sha.encode(), json.dumps([stage_code, prefix, step, seed, p]).encode()]
    for i, (task, mbs) in enumerate(warm_batches):
        parts.append(json.dumps([i, task, [[r['id'], r['label']] for mb in mbs for r in mb]]).encode())
    n_w = 0
    for t in range(1, step + 1):
        for task in (A, B):
            parts.append(json.dumps([t, task, [[r['id'], r['label']] for mb in stream_batches[(t, task)]
                                               for r in mb]]).encode())
        if t < step:
            parts.append(json.dumps([t, actions[t]]).encode())
            n_w += actions[t] != K
        if t + 3 <= step and t in feedback:
            parts.append(json.dumps([t, actions[t], feedback[t]]).encode())
    parts.append(json.dumps([n_w]).encode())
    return sha(*parts)
