"""Self-supervised objectives sharing one interface, so that the federated
engine can train any of them.

Every objective owns a TCN encoder `enc` of identical architecture and exposes
  loss(x, valid, gen) -> scalar loss
  after_step(progress)    progress in [0, 1] over the whole training run
  downstream_encoder()    encoder used to represent stays afterwards
JEPA follows BioBIS (latent prediction, EMA target); MAE reconstructs the
hidden raw inputs; the contrastive objective (SimCLR-style InfoNCE) pulls two
masked views of the same stay together. All three see the same corruption:
a contiguous time block plus 30% of variables hidden.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import T_MAX
from models import JEPA, TCNEncoder, pool_torch, sample_masks

ENC_KW = dict(ch=64, latent=64, causal=False)  # BioBIS: ch=128; halved for CPU-only federation


def drop_variables(x, p, n_desc, gen):
    """Zero all descriptors of a random p fraction of variables, per stay."""
    B, T, D = x.shape
    drop = (torch.rand(B, D // n_desc, generator=gen) < p).to(x.device)
    keep = (~drop).repeat_interleave(n_desc, dim=1)[:, None, :].float()
    return x * keep, drop.repeat_interleave(n_desc, dim=1)


class JEPAObjective(nn.Module):
    def __init__(self, in_dim, var_w=1.0, vital_drop=0.3, n_desc=6):
        super().__init__()
        self.m = JEPA(in_dim, var_w=var_w, vital_drop=vital_drop, n_desc=n_desc, t_max=T_MAX, **ENC_KW)
        self.enc = self.m.enc

    def loss(self, x, valid, gen):
        tgt = sample_masks(valid, gen)
        if tgt.sum() == 0:
            return None
        return self.m.loss(x, valid, tgt)[0]

    def after_step(self, progress):
        self.m.update_target(progress, 1.0)

    def downstream_encoder(self):
        return self.m.tgt


class MAEObjective(nn.Module):
    """Masked reconstruction in input space (generative SSL)."""

    def __init__(self, in_dim, vital_drop=0.3, n_desc=6):
        super().__init__()
        self.enc = TCNEncoder(in_dim, **ENC_KW)
        self.dec = nn.Sequential(nn.Linear(ENC_KW["latent"], 128), nn.GELU(), nn.Linear(128, in_dim))
        self.vital_drop, self.n_desc = vital_drop, n_desc

    def loss(self, x, valid, gen):
        tgt = sample_masks(valid, gen)
        xc, dropped = drop_variables(x, self.vital_drop, self.n_desc, gen)
        rec = self.dec(self.enc(xc, valid, hide=tgt))
        # hidden cells: whole target hours, plus dropped variables at the other valid hours
        hid = (tgt[..., None] | (dropped[:, None, :] & valid[..., None]))
        if hid.sum() == 0:
            return None
        return F.mse_loss(rec[hid], x[hid])

    def after_step(self, progress):
        pass

    def downstream_encoder(self):
        return self.enc


class ContrastiveObjective(nn.Module):
    """InfoNCE between two corrupted views of each stay (contrastive SSL)."""

    def __init__(self, in_dim, vital_drop=0.3, n_desc=6, tau=0.1):
        super().__init__()
        self.enc = TCNEncoder(in_dim, **ENC_KW)
        d = 2 * ENC_KW["latent"]
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 64))
        self.vital_drop, self.n_desc, self.tau = vital_drop, n_desc, tau

    def view(self, x, valid, gen):
        tgt = sample_masks(valid, gen)
        xc, _ = drop_variables(x, self.vital_drop, self.n_desc, gen)
        return F.normalize(self.proj(pool_torch(self.enc(xc, valid, hide=tgt), valid)), dim=1)

    def loss(self, x, valid, gen):
        if len(x) < 2:
            return None
        z1, z2 = self.view(x, valid, gen), self.view(x, valid, gen)
        z = torch.cat([z1, z2])
        sim = z @ z.t() / self.tau
        sim.fill_diagonal_(float("-inf"))
        n = len(x)
        target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(sim.device)
        return F.cross_entropy(sim, target)

    def after_step(self, progress):
        pass

    def downstream_encoder(self):
        return self.enc


OBJECTIVES = {"jepa": JEPAObjective, "mae": MAEObjective, "contrast": ContrastiveObjective}
