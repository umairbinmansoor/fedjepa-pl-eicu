"""HORIZON 6 version of eicu/kaggle/tensors/run.py. Build the eICU stay-level tensors for FedJEPA-PL, following eicu/frozen_config.json (v1.0).
Inputs: cohort kernel outputs (ricu hourly concepts, stays) + raw nurseCharting / vitalAperiodic.
Writes private arrays to /kaggle/working; prints and saves AGGREGATES ONLY."""
import glob, json, time, gc
import numpy as np, pandas as pd
t0 = time.time(); OUT = "/kaggle/working"; T = 32
rep = {}
def find(name): return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]
def log(*a): print(f"[{(time.time()-t0)/60:5.1f} min]", *a, flush=True)

# ---- cohort, eligibility (frozen: >=500 stays, >=10 septic after early-onset exclusion) ----
st = pd.read_csv(find("stays.csv.gz"))
st = st[~(st.septic_abx & (st.onset_abx < 4))].copy()
h = st.groupby("hospital").agg(n=("stay", "size"), s=("septic_abx", "sum"))
elig = sorted(h[(h.n >= 500) & (h.s >= 10)].index)
st = st[st.hospital.isin(elig)].reset_index(drop=True)
rep["eligible"] = {"hospitals": len(elig), "stays": len(st), "septic": int(st.septic_abx.sum())}
log("eligible", rep["eligible"])

# ---- window end: onset hour for cases; matched hour for controls (seed 0) ----
rng = np.random.default_rng(0)
st["end"] = np.nan
cases = st.septic_abx.values
st.loc[cases, "end"] = np.floor(st.loc[cases, "onset_abx"])
for hosp, g in st.groupby("hospital"):
    on = np.floor(g.loc[g.septic_abx, "onset_abx"].values)
    ctrl = g.index[~g.septic_abx.values]
    draw = rng.choice(on, size=len(ctrl), replace=True)
    st.loc[ctrl, "end"] = np.minimum(draw, np.floor(st.loc[ctrl, "los_h"].values))
st["end"] = st["end"].astype(int)
H = 6   # secondary horizon (frozen_config task.horizons): window ends 6 h before the h0 end
st["end"] = st["end"] - H
rep["horizon"] = H
rep["window_end_hour_q"] = {k: st.groupby("septic_abx")["end"].quantile([.1, .5, .9]).unstack().loc[k].round(1).tolist() for k in [False, True]}

VARS = "alb alp alt ast be bicar bili bili_dir bnd bun ca cai ck ckmb cl crea crp dbp fgn fio2 glu hgb hr inr_pt k lact lymph map mch mchc mcv methb mg na neut o2sat pco2 ph phos plt po2 ptt resp sbp temp tnt urine wbc".split()
vix = {v: i for i, v in enumerate(VARS)}
sidx = pd.Series(np.arange(len(st)), index=st.stay.values)
endv = st["end"].values

def window(stay, hour):
    """Keep observations in hours [end-32, end-1] (strictly before the window-end hour) and hour >= 0."""
    s = sidx.reindex(stay).values
    ok = ~np.isnan(s)
    s = np.where(ok, s, 0).astype(np.int64)
    e = endv[s]
    ok &= (hour >= np.maximum(e - T, 0)) & (hour < e)
    return s, ok

parts = []
# ---- ricu hourly concepts ----
for c in pd.read_csv(find("hourly_long.csv.gz"), chunksize=10_000_000, dtype={"var": "category"}):
    c = c[c.value.notna() & c.hour.notna()]
    hr = np.floor(c.hour.values)
    s, ok = window(c.stay.values, hr)
    parts.append(pd.DataFrame({"s": s[ok], "hour": hr[ok].astype(np.int32), "minute": (hr[ok] * 60).astype(np.float32),
                               "v": c["var"].astype(str).map(vix).values[ok].astype(np.int16), "value": c.value.values[ok].astype(np.float32)}))
ricu = pd.concat(parts, ignore_index=True); parts = [ricu]
log("ricu window rows", len(ricu))
cov_ricu = {v: round(ricu.loc[ricu.v == vix[v], "s"].nunique() / len(st), 3) for v in ["temp", "sbp", "dbp", "map"]}
rep["coverage_ricu_only"] = cov_ricu

# ---- additions (frozen config features.eicu_mapping_additions) ----
add = {}
tmp = []
for c in pd.read_csv(find("nurseCharting.csv.gz"), chunksize=5_000_000, low_memory=False,
                     usecols=["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevalname", "nursingchartvalue"]):
    c = c[c.nursingchartcelltypevalname == "Temperature (C)"]
    val = pd.to_numeric(c.nursingchartvalue, errors="coerce").values
    keep = (val >= 25) & (val <= 45)
    off = c.nursingchartoffset.values[keep].astype(float); hr = np.floor(off / 60)
    s, ok = window(c.patientunitstayid.values[keep], hr)
    tmp.append(pd.DataFrame({"s": s[ok], "hour": hr[ok].astype(np.int32), "minute": off[ok].astype(np.float32),
                             "v": np.int16(vix["temp"]), "value": val[keep][ok].astype(np.float32)}))
add["temp"] = pd.concat(tmp, ignore_index=True)
va = pd.read_csv(find("vitalAperiodic.csv.gz"), usecols=["patientunitstayid", "observationoffset",
                 "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"])
for col, v in [("noninvasivesystolic", "sbp"), ("noninvasivediastolic", "dbp"), ("noninvasivemean", "map")]:
    if v == "map" and cov_ricu["map"] > 0.9:
        rep["map_addition"] = f"skipped: ricu map already covers {cov_ricu['map']} of stays (includes noninvasive mean)"; continue
    d = va[va[col].notna()]
    off = d.observationoffset.values.astype(float); hr = np.floor(off / 60)
    s, ok = window(d.patientunitstayid.values, hr)
    add[v] = pd.DataFrame({"s": s[ok], "hour": hr[ok].astype(np.int32), "minute": off[ok].astype(np.float32),
                           "v": np.int16(vix[v]), "value": d[col].values[ok].astype(np.float32)})
del va; gc.collect()
parts += list(add.values())
df = pd.concat(parts, ignore_index=True); del parts, ricu, add; gc.collect()
rep["coverage_final"] = {v: round(df.loc[df.v == vix[v], "s"].nunique() / len(st), 3) for v in VARS}
log("all window rows", len(df))

# ---- descriptors (same definitions as experiments/data.py build_tensor) ----
n, V = len(st), len(VARS)
h0 = df.groupby("s").hour.transform("min").values
rel = (df.hour.values - h0)
rmax = pd.Series(rel).groupby(df.s.values).transform("max").values
rel = rel - np.maximum(rmax - (T - 1), 0)
df = df.assign(rel=rel)[rel >= 0]
span = np.zeros(n, int); np.maximum.at(span, df.s.values, df.rel.values + 1)
has = span > 0
rep["stays_without_window_data"] = int((~has).sum())
df = df.sort_values(["s", "rel", "v", "minute"])
key = (df.s.values.astype(np.int64) * T + df.rel.values) * V + df.v.values
g = df.groupby(key, sort=True).value
C, MU, SD, L = g.count(), g.mean(), g.std(ddof=0).fillna(0), g.last()
cells = C.index.values; del df, g; gc.collect()
def grid(src, fill):
    a = np.full(n * T * V, fill, np.float32); a[cells] = src.values; return a.reshape(n, T, V)
mu_g, sd_g, cnt_g, last_g = grid(MU, np.nan), grid(SD, 0.0), grid(C, 0.0), grid(L, np.nan)
flag = (cnt_g > 0).astype(np.float32)
idx = np.where(flag > 0, np.arange(T)[None, :, None], -1)
ff = np.maximum.accumulate(idx, axis=1); src = np.clip(ff, 0, None)
si, bi = np.arange(n)[:, None, None], np.arange(V)[None, None, :]
mu_f = np.where(ff >= 0, mu_g[si, src, bi], 0.0); last_f = np.where(ff >= 0, last_g[si, src, bi], 0.0)
tsl = np.where(ff >= 0, np.arange(T)[None, :, None] - ff, np.arange(T)[None, :, None]).astype(np.float32)
del mu_g, last_g, idx, ff, src; gc.collect()
X = np.zeros((n, T, 6 * V), np.float32)
X[:, :, 0::6] = np.nan_to_num(mu_f); X[:, :, 1::6] = sd_g; X[:, :, 2::6] = cnt_g
X[:, :, 3::6] = np.nan_to_num(last_f); X[:, :, 4::6] = flag; X[:, :, 5::6] = tsl
del mu_f, last_f, sd_g, cnt_g, flag, tsl; gc.collect()
shift = T - span
src_t = np.arange(T)[None, :] - shift[:, None]
mask = src_t >= 0
for i in range(0, n, 5000):   # right-align in blocks to bound memory
    sl = slice(i, i + 5000)
    X[sl] = np.where(mask[sl, :, None], X[sl][np.arange(min(5000, n - i))[:, None], np.clip(src_t[sl], 0, None)], 0.0)

# ---- keep stays with data; save private arrays ----
keep = np.where(has)[0]
pid = pd.factorize(st.patient)[0]
np.save(f"{OUT}/X.npy", X[keep]); np.save(f"{OUT}/mask.npy", mask[keep])
np.savez(f"{OUT}/meta.npz", y=st.septic_abx.values[keep].astype(np.int64), stay=st.stay.values[keep],
         subj=pid[keep], hospital=st.hospital.values[keep], end=st.end.values[keep], vars=np.array(VARS))
k = st.iloc[keep]
hs = k.groupby("hospital").agg(n=("stay", "size"), s=("septic_abx", "sum"))
rep["final"] = {"stays": len(keep), "septic": int(k.septic_abx.sum()), "prevalence": round(float(k.septic_abx.mean()), 4),
                "hospitals": int(hs.shape[0]), "patients": int(k.patient.nunique()),
                "hosp_stays_q": hs.n.quantile([0, .25, .5, .75, 1]).tolist(), "hosp_septic_q": hs.s.quantile([0, .25, .5, .75, 1]).tolist(),
                "hosp_prev_q": (hs.s / hs.n).quantile([0, .25, .5, .75, 1]).round(3).tolist(),
                "window_hours_q": np.quantile(span[keep], [.1, .25, .5, .75, .9]).tolist(),
                "X_shape": list(X[keep].shape)}
rep["minutes"] = round((time.time() - t0) / 60, 1)
json.dump(rep, open(f"{OUT}/tensor_report.json", "w"), indent=1, default=str)
log("done", rep["final"])
