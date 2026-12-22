"""Exploratory (added after the main results): Fed-TCN at label budgets the frozen grid did not run.

Identical to the ft:scratch condition of downstream.py (same federations, folds, label draws,
TCN, FedAvg schedule, class weighting and seed = draw); only the budgets differ. Predictions go
to RES/ftx/ftx_h{h}_{regime}_f{fold}.npz with the test indices, so merge_ftx.py can add them to
the main prediction files and the unchanged analyze_eicu.py can score them.

Usage: python ft_extra.py --regimes k5d0 ... --horizons 0 --fracs 0.01 --procs 3
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from downstream import FT_ROUNDS, FT_STEPS, N_DRAWS, label_subset


def run_job(job):
    horizon, regime, fold, fracs = job
    import torch
    torch.set_num_threads(1)
    from common import RES, prepare
    from fl import fed_train
    from models import Classifier, TCNEncoder
    from pretext import ENC_KW

    tag = f"h{horizon}_{regime}_f{fold}"
    out_dir = os.path.join(RES, "ftx")
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, f"ftx_{tag}.npz")
    if os.path.exists(final):
        return tag + " (exists)"
    t0 = time.time()
    P = prepare(horizon, fold, regime)
    Z, m, y, tr, te, site, K = P["Z"], P["m"], P["y"], P["tr"], P["te"], P["site"], P["K"]
    s_tr = site[tr]
    preds = {}
    for frac in fracs:
        for draw in range(N_DRAWS):
            key = f"{frac}|{draw}"
            L = label_subset(s_tr, frac, draw, fold, K)
            yl = y[tr][L]
            pw = float((len(yl) - yl.sum()) / max(yl.sum(), 1))
            Xt, Vt = torch.from_numpy(Z[tr][L]), torch.from_numpy(m[tr][L])
            Yt, Wt = torch.from_numpy(yl).float(), torch.ones(len(L))
            cd = [dict(x=Xt[s_tr[L] == k], v=Vt[s_tr[L] == k], y=Yt[s_tr[L] == k], w=Wt[s_tr[L] == k])
                  for k in range(K)]

            def make():
                return Classifier(TCNEncoder(Z.shape[-1], **ENC_KW))

            def loss_fn(mod, bt, g):
                lo = torch.nn.functional.binary_cross_entropy_with_logits(
                    mod(bt["x"], bt["v"]), bt["y"], pos_weight=torch.tensor(pw, device=bt["y"].device), reduction="none")
                return (lo * bt["w"]).sum() / bt["w"].sum()

            def groups(mod):  # as downstream.py from scratch: encoder and head at 1e-3
                return [{"params": mod.enc.parameters(), "lr": 1e-3}, {"params": mod.head.parameters(), "lr": 1e-3}]

            glob, _, _ = fed_train(make, loss_fn, cd, rounds=FT_ROUNDS, local_steps=FT_STEPS, bs=64,
                                   weight_decay=0.01, algo="fedavg", seed=draw, warmup=0.0, groups=groups)
            glob.eval()
            with torch.no_grad():
                dev = next(glob.parameters()).device
                preds[f"ft:scratch|{key}"] = np.concatenate(
                    [torch.sigmoid(glob(torch.from_numpy(Z[te[i:i + 4096]]).to(dev),
                                        torch.from_numpy(m[te[i:i + 4096]]).to(dev))).cpu().numpy()
                     for i in range(0, len(te), 4096)])
            print(f"{tag} {key}: labelled {len(L)} ({int(yl.sum())} pos) {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(final, te=te, keys=np.array(list(preds)), P=np.stack([preds[k] for k in preds]))
    return tag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[0])
    ap.add_argument("--regimes", nargs="+", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.01])
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    js = [(h, r, f, a.fracs) for h in a.horizons for f in a.folds for r in a.regimes]
    with Pool(a.procs) as p:
        for t in p.imap_unordered(run_job, js):
            print("finished", t, flush=True)
