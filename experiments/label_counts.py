"""Exploratory, aggregate-only: how many labelled (and labelled septic) stays each eICU federation
receives at each label budget, using the exact federations, folds and label draws of the main grid.

Prints and writes counts only (no stay-level values). Usage: python label_counts.py <out.json>
Horizon follows the tensors selected by FEDJEPA_EICU_DIR (and FEDJEPA_EICU_FED_DIR for h6).
"""
import json
import sys

import numpy as np

from common import N_FOLDS, eicu_folds, eicu_meta, federation
from downstream import label_subset

REGIMES = [f"k{K}d{d}" for K in (5, 10, 20) for d in range(3)]
FRACS = [0.01, 0.03, 0.06, 0.12, 0.25]
DRAWS = 3


def summ(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                min=float(v.min()), max=float(v.max()), mean=round(float(v.mean()), 2), n=int(len(v)))


meta = eicu_meta()
units = []
for regime in REGIMES:
    hosp = federation(regime)
    K = len(hosp)
    idx = np.where(np.isin(meta["hospital"], hosp))[0]
    y_all, subj, site_all = meta["y"][idx], meta["subj"][idx], np.searchsorted(hosp, meta["hospital"][idx])
    for f, (tr, _) in enumerate(eicu_folds(y_all, subj, site_all, K)):
        s_tr, y_tr = site_all[tr], y_all[tr]
        for fr in FRACS:
            for dr in range(DRAWS):
                L = label_subset(s_tr, fr, dr, f, K)
                pos_by_site = np.bincount(s_tr[L][y_tr[L] == 1], minlength=K)
                units.append(dict(K=K, frac=fr, train_stays=int(len(tr)), train_septic=int(y_tr.sum()),
                                  labelled=int(len(L)), labelled_septic=int(y_tr[L].sum()),
                                  zero_label_hospitals=int((pos_by_site == 0).sum())))

out = {"note": "aggregate counts per evaluation unit (federation x fold x draw), summarised by K and budget",
       "by_K_frac": {}}
for K in (5, 10, 20, "all"):
    for fr in FRACS:
        u = [x for x in units if x["frac"] == fr and (K == "all" or x["K"] == K)]
        out["by_K_frac"][f"K{K}_f{fr}"] = {k: summ([x[k] for x in u]) for k in
                                           ("train_stays", "train_septic", "labelled", "labelled_septic",
                                            "zero_label_hospitals")}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for key, v in out["by_K_frac"].items():
    print(key, "labelled_septic", v["labelled_septic"], "zero_label_hosp", v["zero_label_hospitals"]["mean"], flush=True)
