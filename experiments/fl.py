"""Cross-silo federated training simulated in one process.

One engine serves both self-supervised pretraining and supervised fine-tuning:
the caller supplies a model factory and a per-batch loss. Clients are
stateful (each keeps its own model copy and AdamW state across rounds, as a
hospital server would), and only parameters travel to the server.

Aggregators
  fedavg   sample-weighted parameter mean (McMahan et al. 2017)
  fedprox  fedavg + proximal term mu/2 ||w - w_global||^2 in the local loss (Li et al. 2020)
  fedadam  server Adam on the averaged update as a pseudo-gradient (Reddi et al. 2021)
  fedln    fedavg, but encoder normalisation layers stay local: the LayerNorm
           analogue of FedBN (Li et al. 2021); each client keeps a personalised encoder
  fedema   divergence-aware EMA of the global model into each local model,
           designed for federated BYOL-type SSL (Zhuang et al. 2022)
Non-trainable state (the JEPA target encoder) is averaged, never optimised.
"""
from __future__ import annotations

import copy
import os
import math

import torch

ALGOS = ["fedavg", "fedprox", "fedadam", "fedln", "fedema"]


DEVICE = os.environ.get("FEDJEPA_DEVICE", "cpu")


def device():
    """Resolved per worker process: with FEDJEPA_DEVICE=cuda and several GPUs, worker
    processes are spread over them by process id."""
    if DEVICE == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        return f"cuda:{os.getpid() % torch.cuda.device_count()}"
    return DEVICE


def is_local_key(k):
    """Encoder normalisation layers (kept local under fedln)."""
    return ("enc." in k or "tgt." in k) and (".n1." in k or ".n2." in k)


class Client:
    def __init__(self, model, data, lr, weight_decay, groups=None):
        self.model, self.data = model, data
        self.n = len(next(iter(data.values())))
        params = groups(model) if groups else [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        self.lam = None  # fedema scaling, set after the first round


def _vec(state, keys):
    return torch.cat([state[k].flatten().float() for k in keys])


def n_batches(n, bs):
    """Batches per epoch. A trailing batch of one stay is folded into the
    previous one: a single sample has no batch variance, and the JEPA variance
    hinge then returns NaN and poisons the model."""
    return n // bs if n % bs == 1 and n > bs else math.ceil(n / bs)


def fed_train(make_model, loss_fn, client_data, rounds, lr=1e-3, weight_decay=0.05, algo="fedavg",
              local_epochs=1, local_steps=None, bs=128, seed=0, mu=0.01, server_lr=0.01, fedema_tau=0.7,
              warmup=0.1, after_step=None, log=None, groups=None):
    """client_data: list of dicts of equal-length tensors, one per client.

    local_steps=None runs `local_epochs` passes over each client's data per
    round; an integer runs that many minibatch steps (sampled with
    replacement), which is used for tiny labelled sets. Clients without data
    are skipped. `groups(model)` may return AdamW parameter groups with their
    own learning rates. Returns (global_model, [personalised client models], history).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = device()
    glob = make_model().to(dev)
    client_data = [{k: v.to(dev) for k, v in d.items()} for d in client_data]
    clients = [Client(copy.deepcopy(glob), d, lr, weight_decay, groups) for d in client_data]
    active = [c for c in clients if c.n > 0]
    trainable = [k for k, p in glob.named_parameters() if p.requires_grad]
    all_keys = [k for k, v in glob.state_dict().items() if v.is_floating_point()]
    shared = [k for k in all_keys if not (algo == "fedln" and is_local_key(k))]
    steps_of = {id(c): (local_steps if local_steps else local_epochs * n_batches(c.n, bs)) for c in active}
    adam_m = {k: torch.zeros_like(glob.state_dict()[k]) for k in trainable}
    adam_v = {k: torch.zeros_like(glob.state_dict()[k]) for k in trainable}
    hist = []

    def lr_at(progress):
        if progress < warmup:
            return progress / warmup
        return 0.5 * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup)))

    for r in range(rounds):
        g_state = {k: v.clone() for k, v in glob.state_dict().items()}
        g_params = {k: g_state[k] for k in trainable}
        states, weights, losses = [], [], []
        for c in active:
            st = c.model.state_dict()
            if algo == "fedema" and r > 0:
                # divergence-aware mixing of global into local online weights
                ks = [k for k in trainable]
                div = (_vec(g_state, ks) - _vec(st, ks)).norm().item()
                m = min(c.lam * div, 1.0)
                new = {k: (m * st[k] + (1 - m) * g_state[k]) if k in trainable else st[k] for k in st}
                c.model.load_state_dict(new)
            elif algo == "fedema":
                c.model.load_state_dict(g_state)
            else:
                c.model.load_state_dict({k: (st[k] if k not in shared else g_state[k]) for k in st})
            c.model.train()
            steps = steps_of[id(c)]
            tot, cnt = 0.0, 0
            perm = torch.randperm(c.n, generator=gen)
            for s in range(steps):
                if local_steps:
                    b = torch.randint(0, c.n, (min(bs, c.n),), generator=gen)
                else:
                    nb = n_batches(c.n, bs)
                    i = s % nb
                    b = perm[i * bs:(i + 1) * bs if i < nb - 1 else c.n]
                progress = (r + s / steps) / rounds
                for g in c.opt.param_groups:
                    g["lr"] = g.setdefault("base_lr", g["lr"]) * lr_at(progress)
                batch = {k: v[b] for k, v in c.data.items()}
                loss = loss_fn(c.model, batch, gen)
                if loss is None:
                    continue
                if algo == "fedprox":
                    prox = sum(((p - g_params[k]) ** 2).sum() for k, p in c.model.named_parameters()
                               if p.requires_grad)
                    loss = loss + 0.5 * mu * prox
                c.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in c.model.parameters() if p.requires_grad], 1.0)
                c.opt.step()
                if after_step is not None:
                    after_step(c.model, (r + (s + 1) / steps) / rounds)
                tot += loss.item()
                cnt += 1
            states.append({k: v.detach().clone() for k, v in c.model.state_dict().items()})
            weights.append(c.n)
            losses.append(tot / max(cnt, 1))
            if algo == "fedema" and r == 0:
                ks = trainable
                c.lam = fedema_tau / max((_vec(g_state, ks) - _vec(states[-1], ks)).norm().item(), 1e-8)
        w = torch.tensor(weights, dtype=torch.float32)
        w = w / w.sum()
        avg = {k: sum(wi * s[k].float() for wi, s in zip(w, states)) for k in all_keys}
        new = dict(g_state)
        for k in shared:
            if algo == "fedadam" and k in trainable:
                delta = avg[k] - g_state[k]
                adam_m[k].mul_(0.9).add_(delta, alpha=0.1)
                adam_v[k].mul_(0.99).add_(delta * delta, alpha=0.01)
                new[k] = g_state[k] + server_lr * adam_m[k] / (adam_v[k].sqrt() + 1e-3)
            else:
                new[k] = avg[k]
        glob.load_state_dict(new)
        hist.append(float(sum(wi * l for wi, l in zip(w, losses))))
        if log and (r % 10 == 0 or r == rounds - 1):
            log(f"    {algo} round {r:3d} loss {hist[-1]:.4f}")

    # personalised client models: the global model with any local-only layers restored
    personal = []
    g_state = glob.state_dict()
    for c in clients:
        pm = copy.deepcopy(glob)
        if algo == "fedln":
            st = c.model.state_dict()
            pm.load_state_dict({k: (st[k] if is_local_key(k) else g_state[k]) for k in g_state})
        personal.append(pm)
    return glob, personal, hist
