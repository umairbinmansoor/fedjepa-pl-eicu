"""Probe-only evaluation: federated probe and view-consistent pseudo-labelling
for chosen encoders over a grid of rho. No fine-tuning, so a fold takes about a
minute per encoder. Used for the rho sensitivity analysis and to screen
pretraining schedules. Label subsets, views and the probe are those of
downstream.py, so rho=0.5 reproduces its pl: predictions.

  --enc NAME=TEMPLATE   TEMPLATE may contain {regime} and {fold}
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np


def run(horizon, regime, fold, encs, rhos, fracs, draws, w_pl, out, students=()):
    import torch
    torch.set_num_threads(2)
    from common import K, prepare
    from data import pool
    from downstream import N_VIEWS, VIEW_DROP, fed_logreg, fed_standardise, label_subset, pseudo_label, sigmoid
    from models import TCNEncoder, encode
    from pretext import ENC_KW

    if os.path.exists(out):
        return
    t0 = time.time()
    P = prepare(horizon, fold, regime)
    Z, m, y, subj, tr, te, site = P["Z"], P["m"], P["y"], P["subj"], P["tr"], P["te"], P["site"]
    s_tr, s_te = site[tr], site[te]
    gen = torch.Generator().manual_seed(1234 + fold)  # the same views as downstream.py
    n_var = Z.shape[-1] // 6
    keeps = np.repeat((torch.rand(N_VIEWS, len(tr), n_var, generator=gen) >= VIEW_DROP).numpy(), 6, axis=2)

    def views(v):
        return Z[tr] * keeps[v][:, None, :]

    reps = {"raw": (pool(Z, m), np.stack([pool(views(v), m[tr]) for v in range(N_VIEWS)]))}
    for name, tmpl in encs.items():
        path = tmpl.format(regime=regime, fold=fold)
        enc = TCNEncoder(Z.shape[-1], **ENC_KW)
        enc.load_state_dict(torch.load(path, weights_only=False)["glob"])
        reps[name] = (encode(enc, Z, m), np.stack([encode(enc, views(v), m[tr]) for v in range(N_VIEWS)]))

    preds, plq = {}, {}
    yt = y[tr]
    Fraw = reps["raw"][0]
    std_raw = fed_standardise(Fraw, tr)
    Rtr_s, Rte_s = std_raw(Fraw[tr]), std_raw(Fraw[te])

    def xgb(yy, ww):
        from xgboost import XGBClassifier
        pos = (ww * yy).sum()
        return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=2, eval_metric="logloss",
                             verbosity=0, scale_pos_weight=(ww * (1 - yy)).sum() / max(pos, 1e-9))

    def students_fit(tag, Ia, ya, wa):
        # pseudo-labels from one representation train a different learner
        if "fedlr_raw" in students:
            W3, b3 = fed_logreg(Rtr_s[Ia], ya, wa, s_tr[Ia], K)
            preds[f"stu_fedlr_raw:{tag}"] = sigmoid(Rte_s @ W3 + b3)
        if "local_xgb" in students:
            p = np.full(len(te), yl.mean())
            for k in range(K):
                a, bk = Ia[s_tr[Ia] == k], np.where(s_te == k)[0]
                yk, wk = ya[s_tr[Ia] == k], wa[s_tr[Ia] == k]
                if 0 < yk.sum() < len(yk):
                    p[bk] = xgb(yk, wk).fit(Fraw[tr][a], yk, sample_weight=wk).predict_proba(Fraw[te][bk])[:, 1]
                else:
                    p[bk] = yk.mean()
            preds[f"stu_local_xgb:{tag}"] = p
    for frac in fracs:
        for draw in range(draws):
            L = label_subset(s_tr, frac, draw, fold, K)
            lab = np.zeros(len(tr), bool)
            lab[L] = True
            yl, sl = yt[L], s_tr[L]
            for rep, (R, RV) in reps.items():
                std = fed_standardise(R, tr)
                Ftr, Fte = std(R[tr]), std(R[te])
                W, b = fed_logreg(Ftr[L], yl, np.ones(len(L)), sl, K)
                preds[f"probe:{rep}|{frac}|{draw}"] = sigmoid(Fte @ W + b)
                pv = sigmoid(std(RV) @ W + b)
                for rho in rhos:
                    idx, lb, _ = pseudo_label(pv, lab, yl.mean(), rho=rho)
                    pos = idx[lb == 1]
                    plq[f"{rep}:{rho}|{frac}|{draw}"] = dict(
                        prec_pos=float(yt[pos].mean()) if len(pos) else np.nan, n_pos=len(pos))
                    Ia = np.concatenate([L, idx])
                    wa = np.concatenate([np.ones(len(L)), np.full(len(idx), w_pl)])
                    W2, b2 = fed_logreg(Ftr[Ia], np.concatenate([yl, lb]), wa, s_tr[Ia], K)
                    preds[f"pl:{rep}:{rho}|{frac}|{draw}"] = sigmoid(Fte @ W2 + b2)
                    if students and rho in (0.1, 0.3, 0.5):
                        students_fit(f"{rep}:{rho}|{frac}|{draw}", Ia, np.concatenate([yl, lb]), wa)
            if "local_xgb" in students:  # the same learner on labels alone
                students_fit(f"none|{frac}|{draw}", L, yl, np.ones(len(L)))
                preds.pop(f"stu_fedlr_raw:none|{frac}|{draw}", None)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, y=y[te], subj=subj[te], site=s_te, keys=np.array(list(preds)),
                        P=np.stack(list(preds.values())), plq=np.array(plq, dtype=object))
    print(f"{regime} f{fold} done {time.time() - t0:.0f}s", flush=True)


def report(prefix):
    from analyze import ap
    for regime in ("iid", "label", "case"):
        files = sorted(glob.glob(f"{prefix}_{regime}_f*.npz"))
        if not files:
            continue
        ds = [np.load(f, allow_pickle=True) for f in files]
        y = np.concatenate([d["y"] for d in ds])
        P = {}
        for d in ds:
            for k, p in zip(d["keys"], d["P"]):
                P.setdefault(str(k), []).append(p)
        plq = {}
        for d in ds:
            for k, v in d["plq"].item().items():
                plq.setdefault(k, []).append(v["prec_pos"])
        G = {}
        for k, v in P.items():
            c, fr, dr = k.split("|")
            G.setdefault((c, fr), []).append(ap(y, np.concatenate(v)))
        fracs = sorted({f for _, f in G}, key=float)
        print(f"\n== {regime}: {len(files)} fold(s), AUPRC [mean pseudo-positive precision]")
        print(f"{'condition':24s}" + "".join(f"{f:>16s}" for f in fracs))
        for c in sorted({c for c, _ in G}):
            row = ""
            for f in fracs:
                q = [x for k, v in plq.items() if k.startswith(c.split(":", 1)[1] + "|" + f) for x in v]
                row += f"{np.mean(G[(c, f)]):9.3f}" + (f" [{np.nanmean(q):.2f}]" if c.startswith("pl:") and q else "       ")
            print(f"{c:24s}" + row)


if __name__ == "__main__":
    from common import RES
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--name", required=True)
    ap_.add_argument("--enc", nargs="*", default=[])
    ap_.add_argument("--regimes", nargs="+", default=["iid", "label", "case"])
    ap_.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap_.add_argument("--rhos", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap_.add_argument("--fracs", type=float, nargs="+", default=[0.03, 0.06, 0.12, 0.25])
    ap_.add_argument("--draws", type=int, default=3)
    ap_.add_argument("--w_pl", type=float, default=0.5)
    ap_.add_argument("--students", nargs="*", default=[])
    ap_.add_argument("--report_only", action="store_true")
    a = ap_.parse_args()
    prefix = os.path.join(RES, "probe", a.name)
    encs = dict(e.split("=", 1) for e in a.enc)
    if not a.report_only:
        from common import build_cache
        build_cache(0)
        for f in a.folds:
            for r in a.regimes:
                run(0, r, f, encs, a.rhos, a.fracs, a.draws, a.w_pl, f"{prefix}_{r}_f{f}.npz", a.students)
    report(prefix)
