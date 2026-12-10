"""Fold, hospital and scaling setup shared by pretraining and downstream jobs."""
from __future__ import annotations

import functools
import os

import numpy as np

from data import apply_scaler, build_tensor, fit_scaler, load_cohort
from partition import K, assign

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("FEDJEPA_RES", os.path.join(ROOT, "results"))
N_FOLDS = 5


def cache_path(horizon):
    return os.path.join(RES, "cache", f"cohort_h{horizon}.npz")


def build_cache(horizon):
    """Build the hourly tensor once and store it. Building from the CSVs peaks
    near 1 GB (pandas plus intermediate grids); loading the result needs only
    the final arrays, so parallel workers never repeat the build."""
    path = cache_path(horizon)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    X, m, y, ids, subj = build_tensor(load_cohort(horizon))
    np.savez(path + ".tmp.npz", X=X, m=m, y=y, ids=ids, subj=subj)
    os.replace(path + ".tmp.npz", path)
    return path


@functools.lru_cache(maxsize=1)
def cohort(horizon):
    with np.load(build_cache(horizon)) as d:
        return d["X"], d["m"], d["y"], d["ids"], d["subj"]


def folds(y, subj, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(sgk.split(np.zeros(len(y)), y, subj))


def prepare(horizon, fold, regime):
    """Standardisation uses training-fold moments; in a federation these are
    the exact aggregate of per-hospital sums and sums of squares, so no
    individual record leaves a site. The unstandardised tensor is needed only
    to assign hospitals and is not returned."""
    X, m, y, ids, subj = cohort(horizon)
    tr, te = folds(y, subj)[fold]
    mu, sd = fit_scaler(X, m, rows=tr)
    Z = apply_scaler(X, m, mu, sd)
    site = assign(regime, y, subj, X, m, tr, te, seed=fold) if regime != "none" else np.zeros(len(y), int)
    return dict(Z=Z, m=m, y=y, ids=ids, subj=subj, tr=tr, te=te, site=site)


def pre_path(horizon, pretext, algo, regime, fold):
    return os.path.join(RES, "pre", f"h{horizon}_{pretext}_{algo}_{regime}_f{fold}.pt")
