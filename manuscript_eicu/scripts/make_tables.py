"""Build every LaTeX table of the eICU manuscript from the aggregate analysis files.

Inputs (aggregate only, no patient-level values):
  eicu/results_backup/analysis_eicu_h0_ftx.json  pre-registered analysis plus exploratory Fed-TCN at 1%, horizon 0
  eicu/results_backup/analysis_eicu_h6_ftx.json  the same, horizon 6
Run from the repository root:  python manuscript_eicu/scripts/make_tables.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "manuscript_eicu", "tables")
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

# ---- Table 2: all methods at the 3% budget, both horizons -------------------------------
rows = []
for g, ms in GROUPS:
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{g}}}}}\\\\")
    for m in ms:
        cells = []
        for h in (0, 6):
            cells += [mean(summ(h, "all", 0.03, m, "auprc")), mean(summ(h, "all", 0.03, m, "auroc")),
                      mean(summ(h, "all", 0.03, m, "slope"), 2), mean(summ(h, "all", 0.03, m, "ext_auroc"))]
        rows.append(f"\\quad {m} & " + " & ".join(cells) + "\\\\")
write("tab_main.tex", r"""\begin{table*}[t]
\centering
\caption{All methods at the pre-registered 3\% label budget, averaged over the 135 evaluation units (3 federation sizes $\times$ 3 federations $\times$ 5 folds $\times$ 3 label draws). eICU metrics are computed on held-out patients of the federation's hospitals; MIMIC-IV is the unseen external system, scored without recalibration. Prevalence (chance AUPRC) is 0.112 (h0) and 0.114 (h6) in eICU. Slope: calibration slope (1 is ideal). Local-XGB and Local-LR have no model for an unseen site. 95\% confidence intervals of every mean are in Supplementary Tables~S1--S3.}\label{tab:main}
\small
\resizebox{\textwidth}{!}{\begin{tabular}{lcccc@{\hskip 12pt}cccc}
\toprule
 & \multicolumn{4}{c}{Horizon 0 h (at onset)} & \multicolumn{4}{c}{Horizon 6 h (6 h before onset)}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & \multicolumn{3}{c}{eICU} & MIMIC-IV & \multicolumn{3}{c}{eICU} & MIMIC-IV\\
\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}
Method & AUPRC & AUROC & Slope & AUROC & AUPRC & AUROC & Slope & AUROC\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

# ---- Table 3: primary comparison --------------------------------------------------------
rows = []
for h in (0, 6):
    p = R[h]["primary"]
    best = p["best_comparator"]
    for lab, c in [("All ($n=135$)", p["all_K"])] + [(f"$K={K}$ ($n=45$)", p["by_K"][str(K)]) for K in (5, 10, 20)]:
        rows.append(f"{'h' + str(h) if lab.startswith('All') else ''} & {lab} & "
                    f"{mean(summ(h, 'all' if lab.startswith('All') else lab.split('=')[1].split('$')[0], 0.03, 'FedJEPA-PL', 'auprc'))} & "
                    f"{mean(summ(h, 'all' if lab.startswith('All') else lab.split('=')[1].split('$')[0], 0.03, best, 'auprc'))} & "
                    f"{diff(c)} & {c['win_rate']:.2f}\\\\")
    rows.append("\\midrule" if h == 0 else "")
cm0 = ", ".join(f"{k} {v:.3f}" for k, v in sorted(R[0]["primary"]["comparator_means"].items(), key=lambda x: -x[1]))
cm6 = ", ".join(f"{k} {v:.3f}" for k, v in sorted(R[6]["primary"]["comparator_means"].items(), key=lambda x: -x[1]))
write("tab_primary.tex", r"""\begin{table}[t]
\centering
\caption{Pre-registered primary comparison: FedJEPA-PL minus the best privacy-preserving comparator without JEPA (eICU AUPRC, 3\% budget). The best comparator was chosen on the mean over all 135 units and was Fed-TCN at both horizons (comparator means, h0: """ + cm0 + "; h6: " + cm6 + r"""). Differences are paired within units; brackets give the bootstrap 95\% CI of the mean difference; bold marks intervals that exclude zero. Win: share of units in which FedJEPA-PL is better. The per-$K$ rows are secondary.}\label{tab:primary}
\small
\resizebox{\textwidth}{!}{\begin{tabular}{llcccc}
\toprule
 & Units & FedJEPA-PL & Fed-TCN & Difference [95\% CI] & Win\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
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
\caption{""" + lab + r""" by label budget, mean over units with bootstrap 95\% CI, all federation sizes pooled. Fed-TCN was pre-registered at 3, 12 and 100\%; its 1\% values are exploratory. Pseudo-labelling methods have no 100\% condition.}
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
