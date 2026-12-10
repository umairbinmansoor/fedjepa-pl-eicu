"""Aggregate downstream predictions per (horizon, regime).

Pooled out-of-fold metrics as in BioBIS: draw d of every fold forms one
complete prediction vector over the cohort; metrics are averaged over draws,
and paired differences use a patient-level bootstrap in which both members of
a pair are scored on the same resampled patients. Site-level metrics are
computed on each hospital's own test stays (5 folds x 5 hospitals).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from common import RES

MAIN = "stu:jepa_avg3"  # FedJEPA-PL: raw-descriptor student on 3-epoch FedAvg JEPA pseudo-labels
PAIRS = [(MAIN, b) for b in (
    "probe:jepa_avg3", "pl:jepa_avg3", "probe:raw", "pl:raw", "local_lr:raw", "local_xgb:raw", "lp_local:raw",
    "cen_lr:raw", "cen_xgb:raw", "stu:jepa_cen", "stu:mae_avg3", "stu:con_avg3", "stu:jepa_avg")] + [
    ("probe:jepa_avg3", b) for b in (
        "probe:raw", "probe:jepa_cen", "probe:jepa_avg", "probe:jepa_loc", "probe:mae_avg3", "probe:con_avg3")] + [
    ("stuxgb:jepa_avg3", "local_xgb:raw"), ("stuxgb:jepa_avg3", "stuxgb:raw"),
    ("ft:jepa_avg3", "ft:scratch"), ("plft:jepa_avg3", "ft:jepa_avg3"), ("plft:jepa_avg3", "ft:scratch"),
] + [(f"stu:jepa_{a}", "stu:jepa_avg") for a in ("prox", "adam", "ln", "ema")]  # aggregators, 1-epoch schedule


def ap(y, p):
    """Average precision, identical to sklearn's (ties grouped), faster."""
    o = np.argsort(-p, kind="stable")
    yy, ps = y[o], p[o]
    tp = np.cumsum(yy)
    k = np.arange(1, len(yy) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]
    tp_g, k_g = tp[last], k[last]
    return float((tp_g / k_g * np.diff(np.r_[0, tp_g]) / yy.sum()).sum())


def load(res, horizon, regime):
    files = sorted(glob.glob(os.path.join(res, "down", f"preds_h{horizon}_{regime}_f*.npz")))
    y, subj, site, fold, P, plq = [], [], [], [], defaultdict(list), defaultdict(list)
    for i, f in enumerate(files):
        d = np.load(f, allow_pickle=True)
        y.append(d["y"]); subj.append(d["subj"]); site.append(d["site"]); fold.append(np.full(len(d["y"]), i))
        for k, p in zip(d["keys"], d["P"]):
            P[str(k)].append(p)
        for k, v in d["plq"].item().items():
            plq[k].append(v)
    n = len(files)
    P = {k: np.concatenate(v) for k, v in P.items() if len(v) == n}
    G = defaultdict(dict)
    for k, p in P.items():
        c, fr, dr = k.split("|")
        G[(c, fr)][int(dr)] = p
    G = {k: [v[d] for d in sorted(v)] for k, v in G.items()}
    return np.concatenate(y), np.concatenate(subj), np.concatenate(site), np.concatenate(fold), G, plq, n


def boot_idx(subj, B, seed=0):
    rng = np.random.default_rng(seed)
    pats, inv = np.unique(subj, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    for _ in range(B):
        pick = rng.integers(0, len(pats), len(pats))
        yield np.concatenate([order[starts[i]:starts[i + 1]] for i in pick])


def summarise(res, horizon, regime, B):
    y, subj, site, fold, G, plq, n = load(res, horizon, regime)
    if n == 0:
        return None
    fracs = sorted({f for _, f in G}, key=float)
    conds = sorted({c for c, _ in G})
    out = dict(n=len(y), pos=int(y.sum()), folds=n, summary={}, paired={}, plq={})
    groups = [(f, s) for f in range(n) for s in range(5)]
    for (c, fr), preds in G.items():
        aps = [ap(y, p) for p in preds]
        aucs = [roc_auc_score(y, p) for p in preds]
        site_ap, site_auc = [], []
        for p in preds:
            sa, su = [], []
            for f, s in groups:
                g = (fold == f) & (site == s)
                if y[g].sum() > 0 and y[g].sum() < g.sum():
                    sa.append(ap(y[g], p[g]))
                    su.append(roc_auc_score(y[g], p[g]))
            site_ap.append(sa)
            site_auc.append(su)
        out["summary"][f"{c}|{fr}"] = dict(
            auprc=float(np.mean(aps)), auprc_sd=float(np.std(aps)), auroc=float(np.mean(aucs)),
            site_auprc_mean=float(np.mean([np.mean(s) for s in site_ap])),
            site_auprc_min=float(np.mean([np.min(s) for s in site_ap])),
            site_auroc_mean=float(np.mean([np.mean(s) for s in site_auc])),
            site_auprc_p10=float(np.mean([np.percentile(s, 10) for s in site_ap])), draws=[float(a) for a in aps])
    idx = list(boot_idx(subj, B))
    for A, Bm in PAIRS:
        for fr in fracs:
            if (A, fr) not in G or (Bm, fr) not in G:
                continue
            pa, pb = G[(A, fr)], G[(Bm, fr)]
            delta = float(np.mean([ap(y, u) - ap(y, v) for u, v in zip(pa, pb)]))
            reps = np.array([np.mean([ap(y[ii], u[ii]) - ap(y[ii], v[ii]) for u, v in zip(pa, pb)]) for ii in idx])
            lo, hi = np.percentile(reps, [2.5, 97.5])
            out["paired"][f"{A}-{Bm}|{fr}"] = dict(delta=delta, lo=float(lo), hi=float(hi),
                                                   wins=float(np.mean([ap(y, u) > ap(y, v) for u, v in zip(pa, pb)])))
    for k, vs in plq.items():
        out["plq"][k] = {m: float(np.nanmean([v[m] for v in vs])) for m in vs[0]}
    return out


def main():
    from partition import REGIMES
    a_ = argparse.ArgumentParser()
    a_.add_argument("--res", default=RES)
    a_.add_argument("--horizon", type=int, default=0)
    a_.add_argument("--regimes", nargs="+", default=REGIMES)
    a_.add_argument("--B", type=int, default=2000)
    a = a_.parse_args()
    for r in a.regimes:
        s = summarise(a.res, a.horizon, r, a.B)
        if s is None:
            print(f"{r}: no results")
            continue
        path = os.path.join(a.res, f"summary_h{a.horizon}_{r}.json")
        json.dump(s, open(path, "w"), indent=1)
        print(f"\n=== h{a.horizon} {r}: {s['folds']} folds, {s['n']} stays, {s['pos']} septic, chance {s['pos']/s['n']:.3f}")
        fr_all = sorted({k.split('|')[1] for k in s["summary"]}, key=float)
        conds = sorted({k.split('|')[0] for k in s["summary"]})
        print(f"{'condition':22s}" + "".join(f"{f:>9s}" for f in fr_all))
        for c in conds:
            print(f"{c:22s}" + "".join(f"{s['summary'][f'{c}|{f}']['auprc']:9.3f}" if f"{c}|{f}" in s["summary"]
                                       else f"{'':9s}" for f in fr_all))
        print("paired (AUPRC diff, 95% CI; * excludes 0)")
        for k, v in s["paired"].items():
            flag = "*" if v["lo"] > 0 or v["hi"] < 0 else " "
            print(f"  {k:40s} {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]{flag}")
        print("pseudo-label quality")
        for k, v in sorted(s["plq"].items()):
            print(f"  {k:24s} " + " ".join(f"{m}={x:.3f}" for m, x in v.items()))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
