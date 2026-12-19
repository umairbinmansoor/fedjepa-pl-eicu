"""M6: pre-registered eICU analysis (eicu/frozen_config.json v1.0). Writes AGGREGATES ONLY.

Unit = (federation, fold, label draw). Per unit and method:
  eICU  - AUPRC pooled over the federation's hospitals (primary), AUROC, mean per-hospital
          AUPRC (hospitals with >=1 case in the test fold), calibration slope;
  H2    - pooled AUPRC on test stays of hospitals whose labelled draw had no confirmed case;
  MIMIC - AUPRC, AUROC, calibration slope on the unseen external site (rows with site == K),
          no recalibration. Per-hospital methods have no model for an unseen site: N/A there.
Primary comparison: FedJEPA-PL minus the best privacy-preserving comparator without JEPA
(highest mean eICU AUPRC at the 3% budget over all units), paired within units.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analyze import ap
from common import N_FOLDS, eicu_folds, eicu_meta, federation
from downstream import label_subset

METHODS = {  # frozen_config comparators -> prediction keys
    "FedJEPA-PL": "stu:jepa_avg3", "FedJEPA-PL-XGB": "stuxgb:jepa_avg3",
    "FedJEPA probe": "probe:jepa_avg3", "FedJEPA self-training": "pl:jepa_avg3", "Raw-PL": "pl:raw",
    "Fed-MAE-PL": "stu:mae_avg3", "Fed-CL-PL": "stu:con_avg3",
    "Fed-LR": "probe:raw", "Fed-TCN": "ft:scratch", "Local-XGB": "local_xgb:raw", "Local-LR": "local_lr:raw",
    "Pooled-XGB": "cen_xgb:raw", "Pooled-JEPA-PL": "stu:jepa_cen3",
    "FedJEPA-PL (FedProx)": "stu:jepa_prox3", "FedJEPA-PL (FedLN)": "stu:jepa_ln3",
}
NON_JEPA_PRIVATE = ["Raw-PL", "Fed-MAE-PL", "Fed-CL-PL", "Fed-LR", "Fed-TCN", "Local-XGB", "Local-LR"]
NO_EXTERNAL = {"FedJEPA-PL-XGB", "Local-XGB", "Local-LR", "FedJEPA-PL (FedLN)"}  # per-hospital models
REGIMES = [f"k{K}d{d}" for K in (5, 10, 20) for d in range(3)]


def slope(y, p):
    if np.ptp(p) < 1e-12 or y.min() == y.max():
        return np.nan
    z = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    return float(LogisticRegression(penalty=None, max_iter=1000).fit(z[:, None], y).coef_[0, 0])


def auroc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def unit_metrics(res_dir, horizon=0):
    meta = eicu_meta()
    rows = []
    keys_wanted = set(METHODS.values())
    for regime in REGIMES:
        hosp = federation(regime)
        K = len(hosp)
        idx = np.where(np.isin(meta["hospital"], hosp))[0]
        y_all, subj, site_all = meta["y"][idx], meta["subj"][idx], np.searchsorted(hosp, meta["hospital"][idx])
        folds = eicu_folds(y_all, subj, site_all, K)
        for f in range(N_FOLDS):
            fn = glob.glob(os.path.join(res_dir, "**", f"preds_h{horizon}_{regime}_f{f}.npz"), recursive=True)
            fn = [p for p in fn if "down_ext" in p]
            if not fn:
                print("missing", regime, f, flush=True)
                continue
            d = np.load(fn[0], allow_pickle=True)
            te, y, site = d["te"], d["y"], d["site"]
            tr, te_ref = folds[f]
            ie = site < K
            assert np.array_equal(te[ie], te_ref), "fold mismatch"
            ix = site == K
            s_tr, y_tr = site_all[tr], y_all[tr]
            for key, p in zip(d["keys"], d["P"]):
                c, fr, dr = str(key).split("|")
                if c not in keys_wanted:
                    continue
                fr, dr = float(fr), int(dr)
                L = label_subset(s_tr, fr, dr, f, K)
                zero = [k for k in range(K) if y_tr[L][s_tr[L] == k].sum() == 0]
                pe, ye, se = p[ie], y[ie], site[ie]
                ph = [ap(ye[se == k], pe[se == k]) for k in range(K) if ye[se == k].sum() > 0]
                zm = np.isin(se, zero)
                r = dict(regime=regime, K=K, fold=f, frac=fr, draw=dr, key=c,
                         auprc=ap(ye, pe), auroc=auroc(ye, pe), hosp_auprc=float(np.mean(ph)), slope=slope(ye, pe),
                         n_zero_hosp=len(zero),
                         h2_auprc=ap(ye[zm], pe[zm]) if ye[zm].sum() > 0 else np.nan)
                if ix.any():
                    r.update(ext_auprc=ap(y[ix], p[ix]), ext_auroc=auroc(y[ix], p[ix]), ext_slope=slope(y[ix], p[ix]))
                rows.append(r)
            print("scored", regime, f, flush=True)
    return rows


def ci(v, B=2000, seed=0):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) == 0:
        return None
    bs = np.random.default_rng(seed).choice(v, (B, len(v))).mean(1)
    return dict(mean=round(float(v.mean()), 4), ci95=[round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)],
                range95=[round(float(np.quantile(v, .025)), 4), round(float(np.quantile(v, .975)), 4)], n=len(v))


def main(res_dir, out, horizon=0):
    rows = unit_metrics(res_dir, horizon)
    inv = {v: k for k, v in METHODS.items()}
    U = defaultdict(dict)   # (K or 'all', frac) -> method -> {(regime, fold, draw): row}
    for r in rows:
        name = inv[r["key"]]
        for g in (r["K"], "all"):
            U[(g, r["frac"])].setdefault(name, {})[(r["regime"], r["fold"], r["draw"])] = r
    metrics = ["auprc", "auroc", "hosp_auprc", "slope", "h2_auprc", "ext_auprc", "ext_auroc", "ext_slope"]
    summary = []
    for (g, fr), meths in sorted(U.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        for name, units in meths.items():
            s = dict(K=g, frac=fr, method=name)
            for m in metrics:
                if m.startswith("ext") and name in NO_EXTERNAL:
                    s[m] = "N/A (per-hospital model; no model for an unseen site)"
                    continue
                s[m] = ci([u.get(m, np.nan) for u in units.values()])
            summary.append(s)

    def paired(g, fr, a, b, m):
        A, Bm = U[(g, fr)].get(a, {}), U[(g, fr)].get(b, {})
        common = sorted(set(A) & set(Bm))
        dv = [A[u][m] - Bm[u][m] for u in common if A[u].get(m, np.nan) == A[u].get(m, np.nan)
              and Bm[u].get(m, np.nan) == Bm[u].get(m, np.nan)]
        c = ci(dv)
        if c:
            c["win_rate"] = round(float(np.mean(np.array(dv) > 0)), 3)
        return c

    means = {n: np.nanmean([u["auprc"] for u in U[("all", 0.03)].get(n, {}).values()]) for n in NON_JEPA_PRIVATE
             if U[("all", 0.03)].get(n)}
    best = max(means, key=means.get)
    primary = dict(definition="FedJEPA-PL minus the best privacy-preserving comparator without JEPA, eICU AUPRC, 3% budget",
                   best_comparator=best, comparator_means={k: round(float(v), 4) for k, v in means.items()},
                   all_K=paired("all", 0.03, "FedJEPA-PL", best, "auprc"),
                   by_K={K: paired(K, 0.03, "FedJEPA-PL", best, "auprc") for K in (5, 10, 20)})
    pairs = []
    for (g, fr) in sorted(U, key=lambda x: (str(x[0]), x[1])):
        for b in [n for n in METHODS if n != "FedJEPA-PL"]:
            for m in ("auprc", "auroc", "hosp_auprc", "h2_auprc", "ext_auprc", "ext_auroc"):
                if m.startswith("ext") and b in NO_EXTERNAL:
                    continue
                c = paired(g, fr, "FedJEPA-PL", b, m)
                if c:
                    pairs.append(dict(K=g, frac=fr, vs=b, metric=m, **c))
    json.dump(dict(config="eicu/frozen_config.json v1.0", horizon=horizon, units_scored=len(rows), primary=primary,
                   summary=summary, paired_vs_FedJEPA_PL=pairs), open(out, "w"), indent=1, default=str)
    print("PRIMARY", json.dumps(primary, default=str), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
