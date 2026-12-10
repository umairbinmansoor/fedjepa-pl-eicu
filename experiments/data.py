"""All 44 biomarkers of the Split_1 cohort (BioBIS used 40).

Cohort loading and hourly tensor construction for the Split_1 sepsis cohort.

chart_time in the Moor et al. CSVs is in hours. Each stay is binned hourly
relative to its first observation and right-aligned in a T=T_MAX (32) tensor so that
the last position corresponds to the end of the window (onset for cases,
matched time for controls, minus H hours for the horizon-H files).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

# Folder holding the Moor et al. Split_1 CSVs (train/valid_csv_hor_{0,6}_split_1.csv).
# Set SEPSIS_DATA_DIR to point elsewhere.
DATA_DIR = os.environ.get("SEPSIS_DATA_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "Split_1"))

FEATURE_GROUPS = {
    "vitals": ["sysbp", "diabp", "meanbp", "resprate", "heartrate",
               "spo2_pulsoxy", "tempc"],
    "ventilator": ["cardiacoutput", "o2flow", "peakinsppressure", "fio2",
                    "tvset", "tvobserved", "tvspontaneous", "totalpeeplevel"],
    "labs_common": ["bicarbonate", "bun", "chloride", "creatinine", "glucose",
                     "hematocrit", "hemoglobin", "magnesium", "platelet",
                     "potassium", "sodium", "wbc"],
    "labs_moderate": ["albumin", "bilirubin", "inr", "lactate", "pt", "ptt",
                       "calcium_free", "creatinekinase", "ck_mb"],
    # >99% missing; excluded in BioBIS, included here so every charted biomarker is used
    "labs_rare": ["bands", "fibrinogen", "ldh", "troponin_t"],
    "blood_gas": ["po2_bloodgas", "ph_bloodgas", "pco2_bloodgas", "so2_bloodgas"],
}

VITALS = [f for grp in FEATURE_GROUPS.values() for f in grp]
DESC = ["mu", "sigma", "n", "last", "m", "t"]
N_DESC = len(DESC)
T_MAX = 32  # BioBIS used 48; 32 keeps 96% of stays whole and cuts CPU cost by a third


def load_cohort(horizon: int = 0, data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Union of train and valid files for one horizon, deduplicated by stay.

    The released train/valid files share some stays; the train copy is kept.
    """
    tr = pd.read_csv(os.path.join(data_dir, f"train_csv_hor_{horizon}_split_1.csv"))
    va = pd.read_csv(os.path.join(data_dir, f"valid_csv_hor_{horizon}_split_1.csv"))
    va = va[~va["icustay_id"].isin(set(tr["icustay_id"]))]
    df = pd.concat([tr, va], ignore_index=True)
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    for c in VITALS:  # the horizon >= 6 files omit `bands`; keep the layout identical
        if c not in df.columns:
            df[c] = np.nan
    return df.sort_values(["icustay_id", "chart_time"]).reset_index(drop=True)


def build_tensor(df: pd.DataFrame, cols=VITALS, t_max: int = T_MAX):
    """Returns X [N,T,6*len(cols)], mask [N,T], y [N], stay_ids [N], subject_ids [N]."""
    n_bio = len(cols)
    t = pd.to_numeric(df["chart_time"], errors="coerce").to_numpy()
    keep = ~np.isnan(t)
    df, t = df.loc[keep], t[keep]

    stay_ids, code = np.unique(df["icustay_id"].to_numpy(), return_inverse=True)
    n = len(stay_ids)
    hb = np.floor(t).astype(int)
    h0 = pd.Series(hb).groupby(code).transform("min").to_numpy()
    rel = hb - h0
    # keep the most recent t_max hours if a stay is longer
    rmax = pd.Series(rel).groupby(code).transform("max").to_numpy()
    rel = rel - np.maximum(rmax - (t_max - 1), 0)
    ok = rel >= 0
    df, code, rel = df.loc[ok], code[ok], rel[ok]

    span = np.zeros(n, dtype=int)
    np.maximum.at(span, code, rel + 1)

    y = np.zeros(n, dtype=np.int64)
    subj = np.zeros(n, dtype=np.int64)
    np.maximum.at(y, code, df["label"].to_numpy().astype(np.int64))
    subj[code] = df["subject_id"].to_numpy()

    cell = code * t_max + rel
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    vals.index = cell
    grp = vals.groupby(level=0)
    cnt = grp.count()
    cells = cnt.index.to_numpy()
    C = cnt.to_numpy(np.float32)
    MU = grp.mean().to_numpy(np.float32)
    SD = np.nan_to_num(grp.std(ddof=0).to_numpy(np.float32))
    L = grp.last().to_numpy(np.float32)

    def scatter(src, fill):
        g = np.full((n * t_max, n_bio), fill, dtype=np.float32)
        g[cells] = src
        return g.reshape(n, t_max, n_bio)

    mu_g, sd_g, cnt_g, last_g = scatter(MU, np.nan), scatter(SD, 0.0), scatter(C, 0.0), scatter(L, np.nan)
    flag = (cnt_g > 0).astype(np.float32)

    # forward-fill location descriptors; evidence descriptors are not carried
    idx = np.where(flag > 0, np.arange(t_max)[None, :, None], -1)
    ff = np.maximum.accumulate(idx, axis=1)
    src = np.clip(ff, 0, None)
    si, bi = np.arange(n)[:, None, None], np.arange(n_bio)[None, None, :]
    mu_f = np.where(ff >= 0, mu_g[si, src, bi], 0.0)
    last_f = np.where(ff >= 0, last_g[si, src, bi], 0.0)
    tsl = np.where(ff >= 0, np.arange(t_max)[None, :, None] - ff,
                   np.arange(t_max)[None, :, None]).astype(np.float32)

    X = np.zeros((n, t_max, N_DESC * n_bio), dtype=np.float32)
    X[:, :, 0::N_DESC] = np.nan_to_num(mu_f)
    X[:, :, 1::N_DESC] = sd_g
    X[:, :, 2::N_DESC] = cnt_g
    X[:, :, 3::N_DESC] = np.nan_to_num(last_f)
    X[:, :, 4::N_DESC] = flag
    X[:, :, 5::N_DESC] = tsl

    # right-align: last observed hour sits at position t_max-1
    shift = t_max - span
    src_t = np.arange(t_max)[None, :] - shift[:, None]
    mask = src_t >= 0
    X = np.where(mask[:, :, None], X[np.arange(n)[:, None], np.clip(src_t, 0, None)], 0.0)
    return X.astype(np.float32), mask, y, stay_ids.astype(np.int64), subj


PHYS_DESC = (0, 1, 3)  # mu, sigma, last: physiology only, no measurement-frequency descriptors


def descriptor_subset(X: np.ndarray, keep=PHYS_DESC, n_desc: int = N_DESC) -> np.ndarray:
    """Keep only the named descriptors of every variable.

    build_tensor lays descriptors out strided (X[:, :, d::n_desc] is descriptor d
    of every variable), so the subset is a stack of those strides. Variables stay
    interleaved in the same order.
    """
    n_var = X.shape[2] // n_desc
    cols = [v * n_desc + d for v in range(n_var) for d in keep]
    return np.ascontiguousarray(X[:, :, cols])


def fit_scaler(X: np.ndarray, mask: np.ndarray, rows=None):
    """Moments over valid hours; `rows` restricts to those stays without
    first copying X[rows]."""
    if rows is None:
        v = X[mask]
    else:
        i, t = np.nonzero(mask[rows])
        v = X[rows[i], t]
    return v.mean(0), v.std(0) + 1e-6


def apply_scaler(X, mask, mean, std):
    """In place on one copy of X, so the peak is two arrays, not four."""
    Z = X.astype(np.float32, copy=True)
    Z -= mean
    Z /= std
    Z[~mask] = 0.0
    return Z


def pool(Z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Masked mean concatenated with the last (right-aligned) timestep."""
    w = mask.astype(np.float32)
    mean = np.einsum("ntd,nt->nd", Z, w) / np.clip(w.sum(1, keepdims=True), 1.0, None)
    return np.concatenate([mean, Z[:, -1]], axis=1)
