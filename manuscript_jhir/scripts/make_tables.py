"""Build every LaTeX table of the JHIR manuscript from the aggregate analysis files.

Inputs (aggregate only, no patient-level values):
  eicu/results_backup/analysis_eicu_h0_ftx.json  pre-registered analysis plus exploratory Fed-TCN at 1%, horizon 0
  eicu/results_backup/analysis_eicu_h6_ftx.json  the same, horizon 6
Run from the repository root:  python manuscript_jhir/scripts/make_tables.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "manuscript_jhir", "tables")
os.makedirs(OUT, exist_ok=True)
R = {0: json.load(open(os.path.join(ROOT, "eicu", "results_backup", "analysis_eicu_h0_ftx.json"))),
     6: json.load(open(os.path.join(ROOT, "eicu", "results_backup", "analysis_eicu_h6_ftx.json")))}


def summ(h, K, fr, m, met):
    for s in R[h]["summary"]:
        if str(s["K"]) == str(K) and s["frac"] == fr and s["method"] == m:
            return s.get(met)
    return None


def pair(h, K, fr, vs, met):
    for q in R[h]["paired_vs_FedJEPA_PL"]:
        if str(q["K"]) == str(K) and q["frac"] == fr and q["vs"] == vs and q["metric"] == met:
            return q
    return None


def mean(v, d=3):
    return f"{v['mean']:.{d}f}" if isinstance(v, dict) else "--"


def diff(q, d=3, bold=True):
    if not q:
        return "--"
    lo, hi = q["ci95"]
    s = f"{q['mean']:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"
    sig = lo > 0 or hi < 0
    return f"\\textbf{{{s}}}" if (sig and bold) else s


def write(name, body):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(body)
    print("wrote", name)


GROUPS = [
    ("Proposed", ["FedJEPA-PL", "FedJEPA-PL-XGB"]),
    ("Ablations", ["FedJEPA probe", "FedJEPA self-training", "Raw-PL"]),
    ("Other self-supervised", ["Fed-MAE-PL", "Fed-CL-PL"]),
    ("Supervised", ["Fed-TCN", "Fed-LR", "Local-XGB", "Local-LR"]),
    ("Non-private references", ["Pooled-JEPA-PL", "Pooled-XGB"]),
]

# ---- All methods at the 3% budget: horizon 0 in the main text, horizon 6 in the supplement
for h, name, lab in ((0, "tab_main.tex", "tab:main"), (6, "tabS_main_h6.tex", "tab:s-main6")):
    rows = []
    for g, ms in GROUPS:
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{g}}}}}\\\\")
        for m in ms:
            cells = [mean(summ(h, "all", 0.03, m, k), d) for k, d in
                     (("auprc", 3), ("hosp_auprc", 3), ("auroc", 3), ("slope", 2), ("ext_auprc", 3), ("ext_auroc", 3))]
            rows.append(f"\\quad {m} & " + " & ".join(cells) + "\\\\")
    when = "at onset (horizon 0)" if h == 0 else "6 hours before onset (horizon 6)"
    prev = "0.112 in eICU and 0.291 in MIMIC-IV" if h == 0 else "0.114 in eICU and 0.287 in MIMIC-IV"
    more = " Horizon 6 and all other budgets are in Online Resource 1." if h == 0 else ""
    write(name, r"""\begin{table}[t]
\centering
\caption{All methods at the 3\% label budget, """ + when + r""", averaged over the 135 evaluation units. Chance AUPRC (prevalence) is """ + prev + r""". Hospital-level AUPRC is averaged over hospitals. Slope is the calibration slope (1 is ideal). MIMIC-IV was scored without recalibration; models trained by single hospitals have no version for an unseen site.""" + more + r"""}\label{""" + lab + r"""}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{4}{c}{eICU, held-out patients} & \multicolumn{2}{c}{MIMIC-IV, external}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
Method & \shortstack{AUPRC\\pooled} & \shortstack{AUPRC\\hospital-level} & \shortstack{AUROC\\pooled} & Slope & AUPRC & AUROC\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- FedJEPA-PL minus Fed-TCN on every metric, at the budgets where Fed-TCN was run -----
rows = []
for h in (0, 6):
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{Horizon {h} h}}}}\\\\")
    for met, lab in (("auprc", "eICU AUPRC, pooled"), ("auroc", "eICU AUROC, pooled"),
                     ("hosp_auprc", "eICU AUPRC, hospital-level"), ("h2_auprc", "eICU AUPRC, zero-label hospitals"),
                     ("ext_auprc", "MIMIC-IV AUPRC"), ("ext_auroc", "MIMIC-IV AUROC")):
        qs = [pair(h, "all", fr, "Fed-TCN", met) for fr in (0.01, 0.03, 0.12)]
        def two(q):
            t = f"{q['mean']:+.3f}"
            return f"\\textbf{{{t}}}" if (q["ci95"][0] > 0 or q["ci95"][1] < 0) else t
        rows.append(f"\\quad {lab} & " + " & ".join(two(q) + (f" ($n={q['n']}$)" if met == "h2_auprc" else "") for q in qs) + "\\\\")
        rows.append(" & " + " & ".join(f"{{[{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]}}" for q in qs) + "\\\\[1pt]")
write("tab_tcn.tex", r"""\begin{table}[t]
\centering
\caption{FedJEPA-PL minus Fed-TCN on every metric, at each budget where both were run. Values are mean paired differences over units with bootstrap 95\% CIs; bold marks intervals that exclude zero, and positive values favour FedJEPA-PL. The primary comparison is pooled eICU AUPRC at 3\%, horizon 0. All others are secondary and unadjusted for multiplicity. The 1\% column is exploratory. Zero-label hospitals: $n$ is the number of units that contain at least one; all other cells have $n=135$.}\label{tab:tcn}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\toprule
 & 1\% (exploratory) & 3\% & 12\%\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Simulated vs real hospitals. Simulated values: Table of the earlier study (three partitions).
SIM = {"FedJEPA-PL": (0.429, 0.426, 0.446), "Fed-TCN": (0.316, 0.344, 0.320), "Raw-PL": (0.375, 0.374, 0.375),
       "Fed-LR": (0.361, 0.362, 0.369), "Local-XGB": (0.122, 0.260, 0.142), "Pooled-XGB": (0.363, 0.397, 0.359),
       "FedJEPA probe": (0.393, 0.425, 0.416)}
rows = []
for m in ("Fed-TCN", "Raw-PL", "Fed-LR", "Local-XGB", "FedJEPA probe", "Pooled-XGB"):
    d = [a - b for a, b in zip(SIM["FedJEPA-PL"], SIM[m])]
    rows.append(f"\\quad {m} & {min(d):+.3f} to {max(d):+.3f} & " + " & ".join(diff(pair(h, "all", 0.03, m, "auprc"), bold=False).replace(" [", " {[") + "}" for h in (0, 6)) + "\\\\")
write("tab_contrast.tex", r"""\begin{table}[t]
\centering
\caption{The same method and comparators on simulated and on real hospitals, at the 3\% label budget. Simulated values are ranges over the three partitions of the earlier study, as differences of its mean AUPRCs. Real values are paired differences with 95\% CIs. AUPRC depends on prevalence and label quality, so the signs and the ranking are more comparable than the sizes. Source of the simulated values: the authors' earlier manuscript, unpublished (Section~\ref{sec:intro}).}\label{tab:contrast}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lccc}
\toprule
 & Simulated (MIMIC-III) & \multicolumn{2}{c}{Real (eICU)}\\
\cmidrule(lr){3-4}
 & Horizon 0 & Horizon 0 & Horizon 6\\
\midrule
Hospitals & 5 & 5, 10, 20 & 5, 10, 20\\
Stays; septic & 3,972; 8.9\% & 98,255; 11.2\% & 78,384; 11.4\%\\
Labelled septic stays$^{a}$ & 8 (2--17) & 36 (11--90) & 29 (7--80)\\
FedJEPA-PL, AUPRC & 0.426 to 0.446 & """ + mean(summ(0, "all", 0.03, "FedJEPA-PL", "auprc")) + " & " + mean(summ(6, "all", 0.03, "FedJEPA-PL", "auprc")) + r"""\\
FedJEPA-PL, AUROC & 0.867 to 0.871 & """ + mean(summ(0, "all", 0.03, "FedJEPA-PL", "auroc")) + " & " + mean(summ(6, "all", 0.03, "FedJEPA-PL", "auroc")) + r"""\\
\midrule
\multicolumn{4}{l}{\emph{FedJEPA-PL minus comparator, AUPRC}}\\
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright\footnotesize $^{a}$ Per federation: mean (range) for simulated, median (range) for real
\end{table}
""")

# ---- Table 3: primary comparison --------------------------------------------------------
rows = []
for h in (0, 6):
    p = R[h]["primary"]
    best = p["best_comparator"]
    for lab, c in [("All ($n=135$)", p["all_K"])] + [(f"$K={K}$ ($n=45$)", p["by_K"][str(K)]) for K in (5, 10, 20)]:
        rows.append(f"{h if lab.startswith('All') else ''} & {lab} & "
                    f"{mean(summ(h, 'all' if lab.startswith('All') else lab.split('=')[1].split('$')[0], 0.03, 'FedJEPA-PL', 'auprc'))} & "
                    f"{mean(summ(h, 'all' if lab.startswith('All') else lab.split('=')[1].split('$')[0], 0.03, best, 'auprc'))} & "
                    f"{diff(c)} & {c['win_rate']:.2f}\\\\")
    rows.append("\\midrule" if h == 0 else "")
cm0 = ", ".join(f"{k} {v:.3f}" for k, v in sorted(R[0]["primary"]["comparator_means"].items(), key=lambda x: -x[1]))
cm6 = ", ".join(f"{k} {v:.3f}" for k, v in sorted(R[6]["primary"]["comparator_means"].items(), key=lambda x: -x[1]))
write("tab_primary.tex", r"""\begin{table}[t]
\centering
\caption{Primary comparison: FedJEPA-PL minus the best privacy-preserving comparator without JEPA (eICU AUPRC, 3\% budget). The best comparator was chosen on the mean over all 135 units and was Fed-TCN at both horizons (comparator means, horizon 0: """ + cm0 + "; horizon 6: " + cm6 + r"""). Differences are paired within units; brackets give the bootstrap 95\% CI of the mean difference; bold marks intervals that exclude zero. Win: share of units in which FedJEPA-PL is better. The per-$K$ rows are secondary.}\label{tab:primary}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccc}
\toprule
Horizon & Units & FedJEPA-PL & Fed-TCN & Difference [95\% CI] & Win\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Table 4: paired differences, FedJEPA-PL vs each comparator ------------------------
VS = ["FedJEPA self-training", "FedJEPA probe", "Raw-PL", "Fed-MAE-PL", "Fed-CL-PL", "Fed-TCN", "Fed-LR",
      "Local-XGB", "Pooled-XGB", "Pooled-JEPA-PL"]
rows = []
for h in (0, 6):
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{Horizon {h} h}}}}\\\\")
    for v in VS:
        qs = [pair(h, "all", 0.03, v, m) for m in ("auprc", "h2_auprc", "ext_auprc", "ext_auroc")]
        def top(q):
            if not q:
                return "--"
            t = f"{q['mean']:+.3f}"
            return f"\\textbf{{{t}}}" if (q["ci95"][0] > 0 or q["ci95"][1] < 0) else t
        def bot(q):
            return f"{{\\scriptsize [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]}}" if q else ""
        rows.append(f"\\quad {v} & " + " & ".join(top(q) for q in qs) + "\\\\")
        rows.append(" & " + " & ".join(bot(q) for q in qs) + "\\\\[2pt]")
write("tab_paired.tex", r"""\begin{table}[p]
\centering
\caption{FedJEPA-PL minus each comparator at the 3\% budget, paired within evaluation units (mean difference and bootstrap 95\% CI; bold means the interval excludes zero; positive favours FedJEPA-PL). Zero-label hospitals: hospital-level AUPRC at hospitals whose label draw contained no confirmed septic stay (units without such a hospital are omitted: $n=122$ at h0, 117 at h6). MIMIC-IV columns are blank for per-hospital models, which have no model for an unseen site. All comparisons other than the primary one are secondary.}\label{tab:paired}
\footnotesize
\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{0.82}
\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}
\toprule
vs & \shortstack{eICU\\AUPRC} & \shortstack{Zero-label hospitals\\AUPRC} & \shortstack{MIMIC-IV\\AUPRC} & \shortstack{MIMIC-IV\\AUROC}\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- Table 5: aggregators at K = 10 -----------------------------------------------------
rows = []
for h in (0, 6):
    for m in ["FedJEPA-PL", "FedJEPA-PL (FedProx)", "FedJEPA-PL (FedLN)"]:
        rows.append(f"{'h' + str(h) if m == 'FedJEPA-PL' else ''} & {m.replace('FedJEPA-PL', 'FedAvg') if m == 'FedJEPA-PL' else m.split('(')[1][:-1]} & " +
                    " & ".join(mean(summ(h, 10, fr, m, "auprc")) for fr in (0.01, 0.03, 0.06, 0.12, 0.25)) +
                    f" & {mean(summ(h, 10, 0.03, m, 'ext_auroc'))}\\\\")
    if h == 0:
        rows.append("\\midrule")
write("tab_aggr.tex", r"""\begin{table}[t]
\centering
\caption{Secondary aggregator comparison at $K=10$ (45 units per cell): eICU AUPRC of FedJEPA-PL with the encoder pretrained by FedAvg, FedProx ($\mu=0.01$) or FedLN, all at $E=3$, and MIMIC-IV AUROC at 3\%.}\label{tab:aggr}
\small
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{5}{c}{eICU AUPRC by label budget} & MIMIC-IV\\
\cmidrule(lr){3-7}
 & Aggregator & 1\% & 3\% & 6\% & 12\% & 25\% & AUROC (3\%)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Supplementary: all budgets, CIs ----------------------------------------------------
M = [m for _, ms in GROUPS for m in ms]
for met, lab in (("auprc", "eICU AUPRC"), ("ext_auroc", "MIMIC-IV AUROC"), ("hosp_auprc", "eICU hospital-level AUPRC")):
    rows = []
    for h in (0, 6):
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Horizon {h} h}}}}\\\\")
        for m in M:
            cells = []
            for fr in (0.01, 0.03, 0.06, 0.12, 0.25, 1.0):
                v = summ(h, "all", fr, m, met)
                cells.append(f"{v['mean']:.3f} ({v['ci95'][0]:.3f}--{v['ci95'][1]:.3f})" if isinstance(v, dict) else "--")
            rows.append(f"\\quad {m} & " + " & ".join(cells) + "\\\\")
    write(f"tabS_{met}.tex", r"""\begin{table*}[p]
\centering
\caption{""" + lab + r""" by label budget, mean over units with bootstrap 95\% CI, all federation sizes pooled. Fed-TCN was pre-specified at 3, 12 and 100\%; its 1\% values are exploratory. Pseudo-labelling methods have no 100\% condition.}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{lcccccc}
\toprule
Method & 1\% & 3\% & 6\% & 12\% & 25\% & 100\%\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

# ---- Exploratory: FedJEPA-PL minus Fed-TCN at the 1% budget (Fed-TCN at 1% added after the main results)
rows = []
for h in (0, 6):
    for K in ("all", 5, 10, 20):
        lab = f"h{h}" if K == "all" else ""
        cells = []
        for m in ("auprc", "auroc", "h2_auprc", "ext_auroc"):
            q = pair(h, K, 0.01, "Fed-TCN", m)
            cells.append(diff(q) if q else "--")
        rows.append(f"{lab} & {'All ($n=135$)' if K == 'all' else f'$K={K}$'} & " + " & ".join(cells) + "\\\\")
    if h == 0:
        rows.append("\\midrule")
write("tab_ftx1.tex", r"""\begin{table}[t]
\centering
\caption{Exploratory analysis added after the main results: FedJEPA-PL minus Fed-TCN at the 1\% budget, with Fed-TCN trained with the same code, seeds, federations, folds and label draws as in the main grid. Mean paired difference and bootstrap 95\% CI; bold intervals exclude zero; positive favours FedJEPA-PL.}\label{tab:ftx1}
\footnotesize
\resizebox{\textwidth}{!}{\begin{tabular}{llcccc}
\toprule
 & Units & eICU AUPRC & eICU AUROC & Zero-label hospitals AUPRC & MIMIC-IV AUROC\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
