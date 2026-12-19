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
    if EICU:
        return prepare_eicu(fold, regime)
    X, m, y, ids, subj = cohort(horizon)
    tr, te = folds(y, subj)[fold]
    mu, sd = fit_scaler(X, m, rows=tr)
    Z = apply_scaler(X, m, mu, sd)
    site = assign(regime, y, subj, X, m, tr, te, seed=fold) if regime != "none" else np.zeros(len(y), int)
    return dict(Z=Z, m=m, y=y, ids=ids, subj=subj, tr=tr, te=te, site=site, K=K)


# ------------------------------------------------------------------ eICU (real hospitals)
# FEDJEPA_DATA=eicu switches every stage to the eICU tensors built by the Kaggle kernel
# fedjepa-eicu-tensors, following eicu/frozen_config.json v1.0. A regime is then a federation
# name "k{K}d{d}": K real hospitals drawn with seed d. The MIMIC path above is unchanged.
EICU = os.environ.get("FEDJEPA_DATA") == "eicu"
EICU_DIR = os.environ.get("FEDJEPA_EICU_DIR", "/kaggle/input/fedjepa-eicu-tensors")
FEDERATIONS = [f"k{k}d{d}" for k in (5, 10, 20) for d in (0, 1, 2)]


@functools.lru_cache(maxsize=1)
def eicu_meta():
    with np.load(os.path.join(EICU_DIR, "meta.npz")) as d:
        return {k: d[k] for k in d.files}


def federation(name):
    """Hospital ids of federation k{K}d{d}: drawn without replacement, stratified by
    hospital-size tercile (stays). Each tercile gives K // 3 hospitals; the K % 3 extra
    places go to terciles in a random order. Seed d."""
    K, d = (int(x) for x in name[1:].split("d"))
    fed_dir = os.environ.get("FEDJEPA_EICU_FED_DIR")  # h6: keep the h0 federations (hospital sizes from h0)
    if fed_dir:
        with np.load(os.path.join(fed_dir, "meta.npz")) as dd:
            hosp, n = np.unique(dd["hospital"], return_counts=True)
    else:
        hosp, n = np.unique(eicu_meta()["hospital"], return_counts=True)
    order = hosp[np.argsort(n, kind="stable")]
    terc = np.array_split(order, 3)
    rng = np.random.default_rng(d)
    alloc = [K // 3] * 3
    for t in rng.permutation(3)[:K % 3]:
        alloc[t] += 1
    return np.sort(np.concatenate([rng.choice(terc[t], alloc[t], replace=False) for t in range(3)]))


def eicu_folds(y, subj, site, K, seed=0):
    """5-fold CV inside every hospital, grouped by patient, stratified by label."""
    from sklearn.model_selection import StratifiedGroupKFold
    te_of = np.zeros(len(y), int)
    for k in range(K):
        ik = np.where(site == k)[0]
        sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for f, (_, te) in enumerate(sgk.split(np.zeros(len(ik)), y[ik], subj[ik])):
            te_of[ik[te]] = f
    return [(np.where(te_of != f)[0], np.where(te_of == f)[0]) for f in range(N_FOLDS)]


def prepare_eicu(fold, regime):
    meta = eicu_meta()
    hosp = federation(regime)
    idx = np.where(np.isin(meta["hospital"], hosp))[0]
    X = np.asarray(np.load(os.path.join(EICU_DIR, "X.npy"), mmap_mode="r")[idx])
    m = np.asarray(np.load(os.path.join(EICU_DIR, "mask.npy"), mmap_mode="r")[idx])
    y, subj, ids = meta["y"][idx], meta["subj"][idx], meta["stay"][idx]
    site = np.searchsorted(hosp, meta["hospital"][idx])
    tr, te = eicu_folds(y, subj, site, len(hosp))[fold]
    mu, sd = fit_scaler(X, m, rows=tr)
    Z = apply_scaler(X, m, mu, sd)
    del X
    ext = os.environ.get("FEDJEPA_EXTERNAL")
    if ext:  # unseen external site (MIMIC-IV): eICU fold scaler, site index K, appended to the test set only
        em = np.load(os.path.join(ext, "meta.npz"), allow_pickle=True)
        if "vars" in em and "vars" in meta:
            assert list(em["vars"]) == list(meta["vars"]), "external variables differ"
        me = np.load(os.path.join(ext, "mask.npy"))
        Ze = apply_scaler(np.load(os.path.join(ext, "X.npy"), mmap_mode="r"), me, mu, sd)
        n0 = len(y)
        Z, m = np.concatenate([Z, Ze]), np.concatenate([m, me])
        del Ze
        y = np.concatenate([y, em["y"]])
        subj = np.concatenate([subj, em["subj"] + subj.max() + 1])
        ids = np.concatenate([ids, em["stay"]])
        site = np.concatenate([site, np.full(len(em["y"]), len(hosp))])
        te = np.concatenate([te, n0 + np.arange(len(em["y"]))])
    return dict(Z=Z, m=m, y=y, ids=ids, subj=subj, tr=tr, te=te, site=site, K=len(hosp), hospitals=hosp)


def pre_path(horizon, pretext, algo, regime, fold):
    return os.path.join(RES, "pre", f"h{horizon}_{pretext}_{algo}_{regime}_f{fold}.pt")
