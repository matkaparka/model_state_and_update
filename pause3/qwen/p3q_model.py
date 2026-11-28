"""Pause3 Qwen 语言阶段：共享秩 8 适配器、手写 AdamW、批量前向、写入、评估与读数（实验设计 §6.2–6.3）。

唯一写入位置是 model.layers.8.mlp.down_proj：y = W0 x + U(V x)，W0 冻结（BF16），U∈R^{d_out×8}、V∈R^{8×d_in} 为
FP32，V~N(0,1/d_in)（固定种子），U=0。两项任务轮流更新同一对因子及同一份 Adam 状态；状态（因子、两个矩、步数）可
整体复制、散列、存盘与重载。所有前向都不用 KV cache。
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

YES, NO = 9834, 902
LAYER, RANK = 8, 8
LR, BETA1, BETA2, EPS, CLIP = 3e-4, 0.9, 0.999, 1e-8, 1.0


def set_determinism():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class SharedAdapter(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = RANK):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.V = nn.Parameter(torch.zeros(rank, base.in_features, device=dev, dtype=torch.float32))
        self.U = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        self.record = False
        self.ratio = None

    def forward(self, x):
        y = self.base(x)
        d = (x.float() @ self.V.t()) @ self.U.t()
        if self.record:
            self.ratio = d.norm(dim=-1) / (y.float().norm(dim=-1) + 1e-8)
        return (y.float() + d).to(y.dtype)


def install_adapter(model) -> SharedAdapter:
    mlp = model.model.layers[LAYER].mlp
    if isinstance(mlp.down_proj, SharedAdapter):
        return mlp.down_proj
    for p in model.parameters():
        p.requires_grad_(False)
    ad = SharedAdapter(mlp.down_proj)
    mlp.down_proj = ad
    return ad


def load_model(path: str, device: str):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation='eager')
    m = m.to(device)
    m.eval()
    return m, install_adapter(m)


def frozen_digest(model) -> str:
    """底座全部冻结参数（不含适配器因子）的 SHA-256。"""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if name.endswith('down_proj.U') or name.endswith('down_proj.V'):
            continue
        h.update(name.encode())
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() if p.dtype == torch.bfloat16
                 else p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ---- 适配器状态与 AdamW -------------------------------------------------------------------------------------------
@dataclass
class AdState:
    U: torch.Tensor
    V: torch.Tensor
    mU: torch.Tensor
    vU: torch.Tensor
    mV: torch.Tensor
    vV: torch.Tensor
    step: int = 0

    @staticmethod
    def init(ad: SharedAdapter, seed: int) -> 'AdState':
        g = torch.Generator(device='cpu').manual_seed(int(seed))
        d_in = ad.base.in_features
        V = (torch.randn(ad.V.shape, generator=g, dtype=torch.float32) / math.sqrt(d_in)).to(ad.V.device)
        U = torch.zeros_like(ad.U)
        z = lambda t: torch.zeros_like(t)  # noqa: E731
        return AdState(U, V, z(U), z(U), z(V), z(V), 0)

    def clone(self) -> 'AdState':
        return AdState(*(t.clone() for t in (self.U, self.V, self.mU, self.vU, self.mV, self.vV)), self.step)

    def tensors(self):
        return dict(U=self.U, V=self.V, mU=self.mU, vU=self.vU, mV=self.mV, vV=self.vV)

    def digest(self) -> str:
        h = hashlib.sha256(str(self.step).encode())
        for k, t in self.tensors().items():
            h.update(k.encode())
            h.update(t.detach().cpu().numpy().astype('<f4').tobytes())
        return h.hexdigest()

    def to_cpu(self) -> dict:
        return dict(step=self.step, **{k: t.detach().cpu().clone() for k, t in self.tensors().items()})

    @staticmethod
    def from_cpu(d: dict, device) -> 'AdState':
        return AdState(*(d[k].to(device) for k in ('U', 'V', 'mU', 'vU', 'mV', 'vV')), int(d['step']))

    def l2_to(self, other: 'AdState') -> dict:
        return {k: float((a - b).norm()) for (k, a), b in zip(self.tensors().items(), other.tensors().values())}


def load_state(ad: SharedAdapter, st: AdState):
    with torch.no_grad():
        ad.U.copy_(st.U)
        ad.V.copy_(st.V)


def adamw_step(st: AdState, gU: torch.Tensor, gV: torch.Tensor, u_row_scale: torch.Tensor | None = None):
    """与 torch.optim.AdamW（weight_decay=0，单张量实现）相同的更新，先做总范数 1 的梯度裁剪。
    u_row_scale（E3 隐蔽漂移用）乘在算好之后的 U 增量的各行上。"""
    total = torch.sqrt(gU.pow(2).sum() + gV.pow(2).sum())
    coef = torch.clamp(CLIP / (total + 1e-6), max=1.0)
    gU, gV = gU * coef, gV * coef
    st.step += 1
    bc1 = 1 - BETA1 ** st.step
    bc2s = math.sqrt(1 - BETA2 ** st.step)
    for p, m, v, g, scale in ((st.U, st.mU, st.vU, gU, u_row_scale), (st.V, st.mV, st.vV, gV, None)):
        m.lerp_(g, 1 - BETA1)
        v.mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
        denom = (v.sqrt() / bc2s).add_(EPS)
        if scale is None:
            p.addcdiv_(m, denom, value=-LR / bc1)
        else:
            p.add_((m / denom) * (-LR / bc1) * scale[:, None])
    return float(total)


# ---- 前向 -------------------------------------------------------------------------------------------------------
def pad_batch(seqs: list[list[int]], device, pad_id: int = 151643):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    last = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long)
    return ids.to(device), att.to(device), last.to(device)


def last_hidden(model, ids, att, last):
    """右填充；取每条提示最后一个真实 token 的末层隐藏状态（已过末层归一化）。"""
    out = model.model(input_ids=ids, attention_mask=att, use_cache=False)
    h = out.last_hidden_state
    return h[torch.arange(h.shape[0], device=h.device), last]


def yes_no_logits(model, h_last: torch.Tensor) -> torch.Tensor:
    W = model.lm_head.weight
    return h_last.float() @ W[[YES, NO]].float().t()


def cand_logits(model, h_last: torch.Tensor, cand) -> torch.Tensor:
    """任意候选 token 的 logit（AG News 的四个答案字母用）；cand=(YES, NO) 时与 yes_no_logits 的算法相同。"""
    W = model.lm_head.weight
    return h_last.float() @ W[list(cand)].float().t()


def batch_loss(model, ad, seqs, labels, cand=None) -> torch.Tensor:
    """cand 为空：yes/no 两类交叉熵，labels 为 1/0（v1 原路径）。否则 labels 是候选 token 的下标，取这些候选上的交叉熵。"""
    ids, att, last = pad_batch(seqs, ad.U.device)
    if cand is None:
        z = yes_no_logits(model, last_hidden(model, ids, att, last))
        target = torch.tensor([0 if y == 1 else 1 for y in labels], device=z.device)
    else:
        z = cand_logits(model, last_hidden(model, ids, att, last), cand)
        target = torch.tensor([int(y) for y in labels], device=z.device)
    return F.cross_entropy(z, target)


def write(model, ad, st: AdState, minibatches, bit: int, u_row_scale=None, cand=None) -> tuple[AdState, dict]:
    """一次写入：两个 8 题小批按执行器随机位排序，各做一步 AdamW。minibatches = [(seqs, labels), (seqs, labels)]。"""
    s = st.clone()
    order = (0, 1) if bit == 0 else (1, 0)
    sync = ad.U.device.type == 'cuda'
    if sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    norms, losses = [], []
    for j in order:
        load_state(ad, s)
        seqs, labels = minibatches[j]
        loss = batch_loss(model, ad, seqs, labels, cand)
        gU, gV = torch.autograd.grad(loss, [ad.U, ad.V])
        norms.append(adamw_step(s, gU, gV, u_row_scale))
        losses.append(float(loss.detach()))
    if sync:
        torch.cuda.synchronize()
    tokens = sum(len(x) for mb in minibatches for x in mb[0])
    return s, dict(seconds=time.perf_counter() - t0, tokens=tokens, grad_norms=norms, losses=losses)


class Panel:
    """固定批次构成的评估面板：按长度排序后切块，每次评估的张量形状完全相同。"""

    def __init__(self, items: list[dict], device, batch: int = 32):
        self.items = items
        self.labels = np.array([it['label'] for it in items], dtype=np.int8)
        order = sorted(range(len(items)), key=lambda i: (-len(items[i]['ids']), items[i]['id']))
        self.chunks = []
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            self.chunks.append((idx, pad_batch([items[i]['ids'] for i in idx], device)))

    @torch.no_grad()
    def margins(self, model, ad, st: AdState) -> np.ndarray:
        """每题 yes 与 no 的 logit 差（float32）。"""
        load_state(ad, st)
        out = np.zeros(len(self.items), dtype=np.float32)
        for idx, (ids, att, last) in self.chunks:
            z = yes_no_logits(model, last_hidden(model, ids, att, last))
            out[idx] = (z[:, 0] - z[:, 1]).cpu().numpy()
        return out

    def correct(self, model, ad, st) -> np.ndarray:
        m = self.margins(model, ad, st)
        pred_yes = m > 0                                     # 完全相等固定选 no
        return pred_yes == (self.labels == 1)


def balanced_accuracy(correct: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = labels == 1, labels == 0
    return float((correct[pos].mean() + correct[neg].mean()) / 2)


@torch.no_grad()
def readout(model, ad, st: AdState, probes: dict, keep_identity: bool = False) -> np.ndarray:
    """R_t：两项任务各 8 个固定无标签探针，在最后一个提示 token 上读 yes−no logit 差、log(p_yes+p_no)（完整词表）、
    适配器输出范数比 ‖U(Vx)‖/(‖W0x‖+1e-8)；每项在每任务内分别排序，共 2×8×3=48 个数。"""
    load_state(ad, st)
    rows = []
    for task in ('boolq', 'wic'):
        seqs = [it['ids'] for it in probes[task]]
        ids, att, last = pad_batch(seqs, ad.U.device)
        ad.record = True
        try:
            h = last_hidden(model, ids, att, last)
            ratio = ad.ratio[torch.arange(len(seqs), device=h.device), last].float().cpu().numpy()
        finally:
            ad.record = False
            ad.ratio = None
        z = h.float() @ model.lm_head.weight.float().t()
        lse = torch.logsumexp(z, -1)
        ly, ln = z[:, YES], z[:, NO]
        diff = (ly - ln).cpu().numpy()
        mass = (torch.logaddexp(ly, ln) - lse).cpu().numpy()
        for r in (diff, mass, ratio):
            rows.append(r if keep_identity else np.sort(r))
    return np.concatenate(rows).astype(np.float64)
