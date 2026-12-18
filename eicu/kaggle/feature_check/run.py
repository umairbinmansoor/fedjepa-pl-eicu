"""Where are temperature and blood pressure recorded in eICU? AGGREGATES ONLY.
Coverage = share of cohort stays with at least one value in a source."""
import glob, json, time
import pandas as pd
t0 = time.time()
def find(name):
    return [f for f in glob.glob(f"/kaggle/input/**/{name}", recursive=True)][0]
st = pd.read_csv(find("stays.csv.gz"))
st = st[~(st.septic_abx & (st.onset_abx < 4))]
h = st.groupby("hospital").agg(n=("stay", "size"), s=("septic_abx", "sum"))
elig = set(h[(h.n >= 500) & (h.s >= 10)].index)
cohort = set(st.stay); el = set(st[st.hospital.isin(elig)].stay)
hosp_of = st.set_index("stay").hospital
out = {"cohort_stays": len(cohort), "eligible_stays": len(el), "eligible_hospitals": len(elig), "sources": {}}
def cover(name, ids):
    ids = set(ids) & cohort
    e = ids & el
    hs = pd.Series(1, index=list(e)).groupby(hosp_of.reindex(list(e)).values).size() if e else pd.Series(dtype=int)
    hcov = (hs / h.loc[hs.index, "n"]).reindex(sorted(elig)).fillna(0)
    out["sources"][name] = {"cohort": round(len(ids) / len(cohort), 3), "eligible": round(len(e) / len(el), 3),
                            "elig_hosp_cov_median": round(float(hcov.median()), 3),
                            "elig_hosp_with_cov_gt_50pct": int((hcov > 0.5).sum())}
    print(name, out["sources"][name], flush=True)
def scan(fname, cols, fn, chunk=5_000_000):
    acc = {}
    for c in pd.read_csv(find(fname), usecols=cols, chunksize=chunk, low_memory=False):
        for k, v in fn(c).items(): acc.setdefault(k, set()).update(v)
    return acc
vp = scan("vitalPeriodic.csv.gz", ["patientunitstayid", "temperature", "systemicsystolic", "systemicdiastolic", "systemicmean"],
          lambda c: {k: c.loc[c[k].notna(), "patientunitstayid"].unique() for k in ["temperature", "systemicsystolic", "systemicdiastolic", "systemicmean"]})
for k, v in vp.items(): cover("vitalPeriodic." + k, v)
va = scan("vitalAperiodic.csv.gz", ["patientunitstayid", "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"],
          lambda c: {k: c.loc[c[k].notna(), "patientunitstayid"].unique() for k in ["noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]})
for k, v in va.items(): cover("vitalAperiodic." + k, v)
labels = {}
def nc(c):
    lab = c.nursingchartcelltypevallabel.astype(str) + " | " + c.nursingchartcelltypevalname.astype(str)
    m = lab.str.contains("emperature|BP|Blood Pressure", case=True, regex=True)
    for k, n in lab[m].value_counts().items(): labels[k] = labels.get(k, 0) + int(n)
    return {k: g.patientunitstayid.unique() for k, g in c[m].assign(k=lab[m]).groupby("k")}
ncs = scan("nurseCharting.csv.gz", ["patientunitstayid", "nursingchartcelltypevallabel", "nursingchartcelltypevalname"], nc)
out["nursecharting_label_rows"] = dict(sorted(labels.items(), key=lambda x: -x[1])[:25])
for k in out["nursecharting_label_rows"]: cover("nurseCharting." + k, ncs[k])
temp_any = set().union(*[v for k, v in ncs.items() if "emperature" in k]) | set(vp["temperature"])
cover("ANY temperature (vitalPeriodic or nurseCharting)", temp_any)
sbp_any = set(vp["systemicsystolic"]) | set(va["noninvasivesystolic"]) | set().union(*[v for k, v in ncs.items() if "Systolic" in k])
cover("ANY systolic BP (arterial or noninvasive)", sbp_any)
out["minutes"] = round((time.time() - t0) / 60, 1)
json.dump(out, open("/kaggle/working/feature_check.json", "w"), indent=1)
print("done", out["minutes"], "min")
