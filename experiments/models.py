"""TCN encoder (causal or bidirectional; all experiments use causal=False, see
pretext.ENC_KW), JEPA (context encoder + EMA target encoder + transformer
predictor), and the supervised/fine-tuned classifiers built on the encoder."""
from __future__ import annotations

import copy
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each timestep (no mixing across time)."""

    def __init__(self, ch):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CausalBlock(nn.Module):
    def __init__(self, ch, dilation, k=3, dropout=0.1, causal=True):
        super().__init__()
        p = (k - 1) * dilation
        self.pad = (p, 0) if causal else (p // 2, p - p // 2)
        self.c1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.n1, self.n2 = ChannelNorm(ch), ChannelNorm(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(F.pad(x, self.pad)))))
        h = self.drop(self.n2(self.c2(F.pad(h, self.pad))))
        return F.gelu(x + h)


class TCNEncoder(nn.Module):
    """[B,T,D] -> [B,T,latent]. Positions flagged in `hide` are replaced by a
    learned token before the convolutions, so the encoder never sees them."""

    def __init__(self, in_dim, ch=64, latent=64, dilations=(1, 2, 4, 8), dropout=0.1, causal=True):
        super().__init__()
        self.inp = nn.Linear(in_dim, ch)
        self.mask_tok = nn.Parameter(torch.zeros(ch))
        self.blocks = nn.Sequential(*[CausalBlock(ch, d, dropout=dropout, causal=causal) for d in dilations])
        self.out = nn.Linear(ch, latent)
        self.latent = latent

    def forward(self, x, valid, hide=None):
        h = self.inp(x)
        if hide is not None:
            h = torch.where(hide[..., None], self.mask_tok.expand_as(h), h)
        h = h * valid[..., None]
        h = self.blocks(h.transpose(1, 2)).transpose(1, 2)
        return self.out(h) * valid[..., None]


def pool_torch(z, valid):
    w = valid[..., None].float()
    mean = (z * w).sum(1) / w.sum(1).clamp(min=1.0)
    return torch.cat([mean, z[:, -1]], dim=1)


class Predictor(nn.Module):
    """Transformer over context latents + mask tokens at target positions."""

    def __init__(self, latent, d=64, layers=2, heads=4, t_max=48):
        super().__init__()
        self.inp = nn.Linear(latent, d)
        self.pos = nn.Parameter(torch.randn(1, t_max, d) * 0.02)
        self.mtok = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, latent)

    def forward(self, z_ctx, valid, target):
        h = self.inp(z_ctx)
        h = torch.where(target[..., None], self.mtok.expand_as(h), h) + self.pos
        h = self.tf(h, src_key_padding_mask=~valid)
        return self.out(h)


def sample_masks(valid: torch.Tensor, gen: torch.Generator, p_tail=0.5, rmin=0.2, rmax=0.5):
    """One contiguous target block per stay, sized relative to its own length.
    With prob p_tail the block is the final hours (forecast-style); otherwise
    it is placed uniformly. At least one context bin is always kept; stays with
    a single valid bin get no target."""
    dev, valid = valid.device, valid.cpu()
    B, T = valid.shape
    L = valid.sum(1)
    r = rmin + (rmax - rmin) * torch.rand(B, generator=gen)
    k = torch.clamp((r * L).round().long(), min=1)
    k = torch.minimum(k, (L - 1).clamp(min=0))
    start_valid = T - L  # right-aligned: valid region is [T-L, T)
    tail = torch.rand(B, generator=gen) < p_tail
    off = (torch.rand(B, generator=gen) * (L - k).clamp(min=1).float()).long()
    off = torch.where(tail, L - k, off.clamp(min=1))  # keep first bin as context
    s = start_valid + off
    pos = torch.arange(T)[None, :]
    target = (pos >= s[:, None]) & (pos < (s + k)[:, None]) & valid
    return target.to(dev)


class JEPA(nn.Module):
    def __init__(self, in_dim, latent=64, ch=64, ema=(0.996, 1.0), causal=True, var_w=0.0, mask_kw=None,
                 vital_drop=0.0, time_mask=True, n_desc=6, t_max=48):
        super().__init__()
        self.vital_drop, self.time_mask, self.n_desc = vital_drop, time_mask, n_desc
        self.enc = TCNEncoder(in_dim, ch=ch, latent=latent, causal=causal)
        self.var_w = var_w
        self.mask_kw = mask_kw or {}
        self.tgt = copy.deepcopy(self.enc)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.pred = Predictor(latent, t_max=t_max)
        self.ema = ema

    def loss(self, x, valid, target):
        with torch.no_grad():
            zt = self.tgt(x, valid)
            zt = F.layer_norm(zt, zt.shape[-1:])
        xc = x
        if self.vital_drop > 0:
            # hide whole vital signs (all descriptors, all hours) from the context
            B, T, D = x.shape
            drop = (torch.rand(B, D // self.n_desc) < self.vital_drop).to(x.device)
            xc = x * (~drop).repeat_interleave(self.n_desc, dim=1)[:, None, :].float()
            if not self.time_mask:
                target = valid & drop.any(1)[:, None]
        zc = self.enc(xc, valid, hide=target if self.time_mask else None)
        zp = self.pred(zc, valid, target if self.time_mask else torch.zeros_like(target))
        loss = F.smooth_l1_loss(zp[target], zt[target])
        if self.var_w > 0:
            # variance hinge on pooled context representations (anti-collapse)
            pc = pool_torch(zc, valid)
            loss = loss + self.var_w * F.relu(1.0 - torch.sqrt(pc.var(0) + 1e-4)).mean()
        return loss, zt[target].std(0).mean()

    @torch.no_grad()
    def update_target(self, step, total):
        m = self.ema[1] - (self.ema[1] - self.ema[0]) * (math.cos(math.pi * step / total) + 1) / 2
        for pt, po in zip(self.tgt.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1 - m)


def pretrain_jepa(X, valid, epochs=100, bs=128, lr=1e-3, seed=0, log=None, ckpt=None, ckpt_every=10,
                  **jepa_kw):
    """If `ckpt` is given, full training state is saved every `ckpt_every`
    epochs and training resumes from it when the file exists."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X, valid = torch.from_numpy(X), torch.from_numpy(valid)
    model = JEPA(X.shape[-1], **jepa_kw)
    params = list(model.enc.parameters()) + list(model.pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    n = len(X)
    steps_per = math.ceil(n / bs)
    total = epochs * steps_per
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    step, hist, start = 0, [], 0
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"])
        torch.set_rng_state(st["rng"])
        step, hist, start = st["step"], st["hist"], st["epoch"]
        if log:
            log(f"    resumed pretraining at epoch {start}")
    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, sd = 0.0, 0.0
        for i in range(steps_per):
            b = perm[i * bs:(i + 1) * bs]
            xb, vb = X[b], valid[b]
            tgt = sample_masks(vb, gen, **model.mask_kw)
            if tgt.sum() == 0:
                continue
            loss, s = model.loss(xb, vb, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_target(step, total)
            tot += loss.item()
            sd += s.item()
        hist.append((tot / steps_per, sd / steps_per))
        if log and (ep % 10 == 0 or ep == epochs - 1):
            log(f"    jepa ep {ep:3d} loss {hist[-1][0]:.4f} target-std {hist[-1][1]:.3f}")
        if ckpt and (ep + 1) % ckpt_every == 0 and ep + 1 < epochs:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            gen=gen.get_state(), rng=torch.get_rng_state(), step=step, hist=hist,
                            epoch=ep + 1), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    return model, hist


@torch.no_grad()
def encode(encoder, X, valid, bs=512):
    encoder.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        vb = torch.from_numpy(valid[i:i + bs])
        out.append(pool_torch(encoder(xb, vb), vb).numpy())
    return np.concatenate(out)


class Classifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.enc = encoder
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(2 * encoder.latent, 1)

    def forward(self, x, valid):
        return self.head(self.drop(pool_torch(self.enc(x, valid), valid))).squeeze(-1)


def train_classifier(encoder, X, valid, y, steps=400, bs=64, lr_enc=1e-3, lr_head=1e-3, seed=0):
    """Fixed-step training (no labelled validation set is assumed to exist in
    the low-label regime). Class imbalance handled with pos_weight."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Classifier(encoder)
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": lr_enc},
        {"params": model.head.parameters(), "lr": lr_head},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X, valid, yt = torch.from_numpy(X), torch.from_numpy(valid), torch.from_numpy(y).float()
    pw = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32)
    n = len(X)
    model.train()
    for s in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen)
        loss = F.binary_cross_entropy_with_logits(model(X[b], valid[b]), yt[b], pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict(model, X, valid, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]), torch.from_numpy(valid[i:i + bs]))).numpy())
    return np.concatenate(out)
