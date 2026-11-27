"""Track A decoder-only transformer (review 01, §4.1).

Pre-norm, RMSNorm, rotary positions, SwiGLU, QK-norm, tied embeddings,
depth-scaled residual init, z-loss. Requires PyTorch >= 2.4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    n_layer: int = 14
    d_model: int = 896
    n_head: int = 14
    seq_len: int = 2048
    rope_theta: float = 10_000.0
    ffn_mult: float = 8 / 3  # SwiGLU hidden = mult * d, keeps ~8 d^2 FFN params


# Ladder from review 01 §3.2 (vocab 32,768, context 2,048, 20 tokens per total parameter).
LADDER = {
    "S1": dict(n_layer=6, d_model=384, n_head=6),
    "S2": dict(n_layer=8, d_model=512, n_head=8),
    "S3": dict(n_layer=10, d_model=640, n_head=10),
    "S4": dict(n_layer=12, d_model=768, n_head=12),
    "S5": dict(n_layer=14, d_model=896, n_head=14),
    "S6": dict(n_layer=20, d_model=1152, n_head=18),
}


def ladder_config(name: str, **overrides) -> GPTConfig:
    return GPTConfig(**{**LADDER[name], **overrides})


def rope_cache(cfg: GPTConfig, device=None):
    hd = cfg.d_model // cfg.n_head
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    freqs = torch.outer(torch.arange(cfg.seq_len, device=device).float(), inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.shape[-2]], sin[: x.shape[-2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.h, self.hd = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)  # QK-norm

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.d_model / 64 + 0.5) * 64
        self.gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n1, self.attn = nn.RMSNorm(cfg.d_model), Attention(cfg)
        self.n2, self.mlp = nn.RMSNorm(cfg.d_model), SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = nn.RMSNorm(cfg.d_model)
        cos, sin = rope_cache(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # scale residual-branch outputs by depth
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, z_loss: float = 1e-4):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = F.linear(self.norm(x), self.emb.weight).float()  # tied unembedding
        if targets is None:
            return logits, None, None
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        z = torch.logsumexp(logits, dim=-1).pow(2).mean()  # keeps output logits bounded
        return logits, ce + z_loss * z, ce

    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "non_embedding": total - self.emb.weight.numel()}


def approx_params(cfg: GPTConfig) -> dict:
    """Analytic counts used in the ladder tables: N_nonemb = 12 L d^2, N_total adds tied V*d."""
    non_emb = 12 * cfg.n_layer * cfg.d_model ** 2
    return {"non_embedding": non_emb, "total": non_emb + cfg.vocab_size * cfg.d_model}


def train_flops_per_token(cfg: GPTConfig, causal: bool = True) -> float:
    """6*N_total (tied logits included) + attention matmuls (12*L*T*d, halved for causal kernels)."""
    attn = 12 * cfg.n_layer * cfg.seq_len * cfg.d_model * (0.5 if causal else 1.0)
    return 6 * approx_params(cfg)["total"] + attn
