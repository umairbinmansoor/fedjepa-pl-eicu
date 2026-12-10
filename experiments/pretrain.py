"""Label-free pretraining jobs. One job = (horizon, pretext, algo, regime, fold).

algo is a federated aggregator (fl.ALGOS), 'central' (all training stays
pooled at one site: the non-private reference) or 'local' (each hospital
pretrains alone on its own stays: no collaboration). Labels are never read.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import os
import time
from multiprocessing import Pool

ROUNDS = 40  # one local epoch per round, i.e. 40 passes over the federation's data
BS = 32      # local batch at every site, the pooled reference included; with 128 a
             # hospital of ~640 stays takes only 5 steps per round and FedAvg under-trains


def run_job(job):
    horizon, pretext, algo, regime, fold, rounds, local_epochs = job
    import torch
    torch.set_num_threads(1)
    from common import K, cohort, pre_path, prepare
    from fl import fed_train
    from pretext import OBJECTIVES

    out = pre_path(horizon, pretext, algo, regime, fold)
    if (rounds, local_epochs) != (ROUNDS, 1):  # schedule variants never overwrite the main runs
        out = out.replace(".pt", f"_R{rounds}E{local_epochs}.pt")
    if os.path.exists(out):
        return out + " (exists)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    logf = open(out.replace(".pt", ".log"), "w")

    def log(msg):
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    P = prepare(horizon, fold, regime)
    Z, m, tr, site = P["Z"], P["m"], P["tr"], P["site"]
    in_dim = Z.shape[-1]
    # slice out the training stays (pooled, or one block per hospital), then free the cohort
    if algo == "central":
        parts = [dict(x=torch.from_numpy(Z[tr]), v=torch.from_numpy(m[tr]))]
    else:
        parts = [dict(x=torch.from_numpy(Z[tr[site[tr] == k]]), v=torch.from_numpy(m[tr[site[tr] == k]]))
                 for k in range(K)]
    del P, Z, m
    cohort.cache_clear()
    gc.collect()

    def make():
        return OBJECTIVES[pretext](in_dim)

    def loss_fn(mod, b, gen):
        return mod.loss(b["x"], b["v"], gen)

    def after(mod, p):
        mod.after_step(p)

    kw = dict(rounds=rounds, local_epochs=local_epochs, bs=BS, seed=fold, after_step=after, log=log)
    res = {}
    if algo == "central":
        g, _, hist = fed_train(make, loss_fn, parts, algo="fedavg", **kw)
        res = dict(glob=g.downstream_encoder().state_dict(), hist=hist)
    elif algo == "local":
        personal, hists = [], []
        for k in range(K):
            g, _, hist = fed_train(make, loss_fn, [parts[k]], algo="fedavg", **kw)
            personal.append(g.downstream_encoder().state_dict())
            hists.append(hist)
        res = dict(personal=personal, hist=hists)
    else:
        g, pers, hist = fed_train(make, loss_fn, parts, algo=algo, **kw)
        res = dict(glob=g.downstream_encoder().state_dict(), hist=hist)
        if algo == "fedln":
            res["personal"] = [p.downstream_encoder().state_dict() for p in pers]
    res["seconds"] = time.time() - t0
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    log(f"done {res['seconds']:.0f}s")
    return out


def jobs(horizons, folds, plan, rounds, local_epochs=1, regimes=None, pretexts=None):
    """Ordered by plan, so the main comparison is complete for every fold first."""
    from fl import ALGOS
    from partition import REGIMES
    REGIMES = regimes or REGIMES
    js = []
    for step in plan:
        for h, f in itertools.product(horizons, folds):
            if step == "schedule":  # FedAvg pretraining under a different communication schedule
                js += [(h, p, "fedavg", r, f, rounds) for r in REGIMES for p in (pretexts or ["jepa"])]
            elif step == "main":
                js += [(h, "jepa", "central", "none", f, rounds)]
                js += [(h, "jepa", a, r, f, rounds) for r in REGIMES for a in ["fedavg", "local"]]
            elif step == "fl":
                js += [(h, "jepa", a, r, f, rounds) for r in REGIMES for a in ALGOS if a != "fedavg"]
            elif step == "ssl":
                js += [(h, p, "fedavg", r, f, rounds) for r in REGIMES for p in ["mae", "contrast"]]
    return [j + (local_epochs,) for j in js]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--plan", nargs="+", default=["main", "fl", "ssl"])
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--regimes", nargs="+", default=None)
    ap.add_argument("--pretexts", nargs="+", default=None)
    ap.add_argument("--procs", type=int, default=2)  # two physical cores
    a = ap.parse_args()
    from common import build_cache
    for h in a.horizons:  # build the tensor cache once, before workers start
        build_cache(h)
    js = jobs(a.horizons, a.folds, a.plan, a.rounds, a.local_epochs, a.regimes, a.pretexts)
    print(f"{len(js)} jobs", flush=True)
    with Pool(a.procs) as p:
        for r in p.imap_unordered(run_job, js):
            print("finished", r, flush=True)
