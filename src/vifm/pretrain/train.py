"""Track A training loop: WSD schedule, accumulation, atomic checkpoints, exact resume (review 01, §4.3)."""
from __future__ import annotations

import os
import random
import time

import numpy as np
import torch

from .data import TokenStream
from .model import GPT, GPTConfig


def wsd_lr(step: int, total: int, peak: float, warmup: int, decay_frac: float = 0.2, floor: float = 0.0) -> float:
    """Warmup-stable-decay. Branch the decay at 25/50/100% of the budget to get several (N, D) points per run."""
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return peak
    return floor + (peak - floor) * (total - step) / max(1, total - decay_start)


def param_groups(model, wd: float = 0.1):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "emb" in n else decay).append(p)  # no weight decay on norms/embeddings
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def save_ckpt(path: str, model, opt, step: int, cfg: GPTConfig) -> None:
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__,
             "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
             "git_commit": os.environ.get("GIT_COMMIT", "unknown")}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: never a half-written checkpoint


def train(data_path: str, ckpt_path: str, cfg: GPTConfig = GPTConfig(), total_steps: int = 12_500,
          batch_size: int = 16, accum: int = 8, peak_lr: float = 3e-3, warmup: int = 500,
          ckpt_every_s: float = 1200, device: str = "cuda", seed: int = 0, max_steps: int | None = None,
          log=print) -> dict:
    """Train (or resume) until ``total_steps``; ``max_steps`` stops early to simulate a disconnect.

    Returns {"model", "step", "losses"} where losses are the per-step cross-entropies of this session.
    """
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model), lr=peak_lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=(device == "cuda"))
    step = 0
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        torch.set_rng_state(st["rng"]["torch"])
        np.random.set_state(st["rng"]["numpy"])
        random.setstate(st["rng"]["python"])
    stream = TokenStream(data_path, cfg.seq_len, batch_size, seed=seed)
    cmodel = torch.compile(model) if device == "cuda" else model
    last, losses = time.time(), []
    end = total_steps if max_steps is None else min(total_steps, step + max_steps)
    while step < end:
        for g in opt.param_groups:
            g["lr"] = wsd_lr(step, total_steps, peak_lr, warmup)
        ce_sum = 0.0
        for micro in range(accum):
            x, y = (t.to(device, non_blocking=True) for t in stream.batch(step * accum + micro))
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                _, loss, ce = cmodel(x, y)
            (loss / accum).backward()
            ce_sum += ce.item() / accum  # NOTE: syncs every micro-step; batch the sync at scale
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            raise FloatingPointError(f"non-finite grad norm at step {step}: roll back to the last checkpoint")
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        losses.append(ce_sum)
        if step % 50 == 0:
            log(f"step {step} ce {ce_sum:.4f} gnorm {gnorm:.3f} lr {opt.param_groups[0]['lr']:.2e}")
        if time.time() - last > ckpt_every_s or step == end:
            save_ckpt(ckpt_path, model, opt, step, cfg)
            last = time.time()
    return {"model": model, "step": step, "losses": losses}
