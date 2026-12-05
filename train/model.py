"""Char-level transformer language model for Paperweight.

Design constraints come from the deployment target, not from the training box:

* The forward pass must be re-implementable in plain JavaScript inside a PDF, so
  no exotic ops: only matmul, softmax, layer norm, GELU, embedding lookup and a
  causal mask. Everything else (conv, ROPE, sliding window) is banned because
  the audit scripts on the JS side would have to match it bit-for-bit.
* The whole weight blob is quantised to int8 and embedded as text in the PDF, so
  parameter count is a hard budget. `n_params()` is printed by the exporter and
  appears in STATUS.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

# Tensor names are fixed strings: the JS loader looks them up by name, and the
# exporter writes a manifest mapping name -> {shape, offset} into the blob.
TENSOR_NAMES = (
    "tok_emb", "pos_emb",
    "ln1_w", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b",
    "ln2_w", "ln2_b", "ff1_w", "ff1_b", "ff2_w", "ff2_b",
)


@dataclass
class Config:
    vocab_size: int = 41
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    ctx: int = 128
    ffn_mult: int = 4
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.n_head = cfg.n_head
        self.ln1_w = nn.Parameter(torch.ones(d))
        self.ln1_b = nn.Parameter(torch.zeros(d))
        # Fused QKV: one matmul, then split. Fewer ops to mirror in JS.
        self.attn_w = nn.Parameter(torch.empty(3 * d, d))
        self.attn_b = nn.Parameter(torch.zeros(3 * d))
        self.proj_w = nn.Parameter(torch.empty(d, d))
        self.proj_b = nn.Parameter(torch.zeros(d))
        self.ln2_w = nn.Parameter(torch.ones(d))
        self.ln2_b = nn.Parameter(torch.zeros(d))
        self.ff1_w = nn.Parameter(torch.empty(cfg.ffn_mult * d, d))
        self.ff1_b = nn.Parameter(torch.zeros(cfg.ffn_mult * d))
        self.ff2_w = nn.Parameter(torch.empty(d, cfg.ffn_mult * d))
        self.ff2_b = nn.Parameter(torch.zeros(d))
        for w in (self.attn_w, self.proj_w, self.ff1_w, self.ff2_w):
            nn.init.normal_(w, std=0.02)

    def forward(self, x: torch.Tensor, cosine: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = _layer_norm(x, self.ln1_w, self.ln1_b)
        qkv = h @ self.attn_w.T + self.attn_b          # (B,T,3D)
        q, k, v = qkv.split(D, dim=-1)
        heads = self.n_head
        hd = D // heads
        q = q.view(B, T, heads, hd).transpose(1, 2)
        k = k.view(B, T, heads, hd).transpose(1, 2)
        v = v.view(B, T, heads, hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)   # (B,nh,T,T)
        att = att.masked_fill(cosine == 0, float("-inf"))
        att = torch.softmax(att.float(), dim=-1).to(x.dtype)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + (y @ self.proj_w.T + self.proj_b)
        h = _layer_norm(x, self.ln2_w, self.ln2_b)
        h = _gelu(h @ self.ff1_w.T + self.ff1_b)
        x = x + (h @ self.ff2_w.T + self.ff2_b)
        return x


def _layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def _gelu(x: torch.Tensor) -> torch.Tensor:
    # tanh approximation: JS has Math.tanh, and it matches this formula exactly
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.pos_emb = nn.Parameter(torch.empty(cfg.ctx, cfg.d_model))
        nn.init.normal_(self.tok_emb, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.01)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        mask = torch.tril(torch.ones(cfg.ctx, cfg.ctx))
        self.register_buffer("causal", mask, persistent=False)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb[idx] + self.pos_emb[:T]
        cosine = self.causal[:T, :T][None, None]
        for blk in self.blocks:
            x = blk(x, cosine)
        return x @ self.tok_emb.T          # weight tying: head shares tok_emb
