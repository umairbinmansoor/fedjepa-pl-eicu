"""Figures and LaTeX tables for the manuscript, generated from the analysis
summaries so that no number is transcribed by hand.

Writes manuscript/figures/fig_*.pdf and manuscript/tab_*.tex.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RES

ROOT = os.path.dirname(os.path.abspath(__file__))
MS = os.path.join(ROOT, "..", "manuscript")
FIG = os.path.join(MS, "figures")
REGIMES = ["iid", "label", "case"]
RNAME = {"iid": "IID", "label": "Label skew", "case": "Case-mix skew"}
FRACS = ["0.03", "0.06", "0.12", "0.25", "1.0"]
MAIN = "stu:jepa_avg3"

# fixed categorical order (validated palette); grey is reserved for references
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GREY, INK, INK2 = "#8a8986", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6,
})

NAMES = {
    MAIN: "FedJEPA-PL (ours)", "probe:jepa_avg3": "FedJEPA probe", "pl:jepa_avg3": "FedJEPA self-training",
    "probe:raw": "Fed-LR", "stu:raw": "Raw-PL", "pl:raw": "Raw-PL", "local_lr:raw": "Local-LR", "local_xgb:raw": "Local-XGB",
    "lp_local:raw": "Local-LS", "stuxgb:jepa_avg3": "FedJEPA-PL-XGB", "stuxgb:raw": "Raw-PL-XGB",
    "ft:scratch": "Fed-TCN", "ft:jepa_avg3": "FedJEPA-FT", "plft:jepa_avg3": "FedJEPA-PL-FT",
    "stu:mae_avg3": "Fed-MAE-PL", "stu:con_avg3": "Fed-CL-PL", "probe:mae_avg3": "Fed-MAE probe",
    "probe:con_avg3": "Fed-CL probe", "iforest": "Isolation forest", "lof": "LOF", "fedpca": "Fed-PCA",
    "cen_lr:raw": "Pooled-LR", "cen_xgb:raw": "Pooled-XGB", "stu:jepa_cen": "Pooled-JEPA-PL",
    "probe:jepa_cen": "Pooled-JEPA probe", "probe:jepa_loc": "Local-JEPA probe",
    "stu:jepa_avg": "FedJEPA-PL, 1 epoch/round",
}


def load():
    return {r: json.load(open(os.path.join(RES, f"summary_h0_{r}.json"))) for r in REGIMES}


def val(S, r, c, f, m="auprc"):
    return S[r]["summary"].get(f"{c}|{f}", {}).get(m, np.nan)


def pair(S, r, a, b, f):
    return S[r]["paired"].get(f"{a}-{b}|{f}")


# ---------------------------------------------------------------- figures
def fig_sites():
    from common import prepare
    from partition import K
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, r in zip(axs, REGIMES):
        P = prepare(0, 0, r)
        tr, s, y = P["tr"], P["site"], P["y"]
        n = np.array([(s[tr] == k).sum() for k in range(K)])
        pos = np.array([y[tr][s[tr] == k].sum() for k in range(K)])
        x = np.arange(K)
        ax.bar(x, n - pos, 0.62, color=C[0], label="non-septic", edgecolor="white", linewidth=1)
        ax.bar(x, pos, 0.62, bottom=n - pos, color=C[1], label="septic", edgecolor="white", linewidth=1)
        for i in range(K):
            ax.text(x[i], n[i] + 25, f"{100 * pos[i] / n[i]:.0f}%", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(x, [f"H{i + 1}" for i in range(K)])
        ax.set_title(RNAME[r], color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 1450)
    axs[0].set_ylabel("Training stays (fold 1)")
    axs[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_sites.pdf"))
    plt.close(fig)


def fig_budget(S):
    series = [  # (condition, colour, marker, linestyle)
        (MAIN, C[0], "o", "-"), ("probe:raw", C[1], "s", "-"), ("stu:raw", C[2], "^", "-"),
        ("local_xgb:raw", C[3], "D", "-"), ("cen_xgb:raw", C[4], "v", "--"), ("stu:jepa_cen", C[5], "X", "--"),
    ]
    x = np.array([float(f) * 100 for f in FRACS])
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for ax, r in zip(axs, REGIMES):
        ax.axhline(S[r]["pos"] / S[r]["n"], color=GREY, lw=1, ls=":")
        for c, col, mk, ls in series:
            yv = np.array([val(S, r, c, f) for f in FRACS])
            ok = ~np.isnan(yv)
            ax.plot(x[ok], yv[ok], color=col, marker=mk, ms=4.5, ls=ls, mec="white", mew=0.6,
                    label=NAMES[c], zorder=3 if c == MAIN else 2, lw=2.2 if c == MAIN else 1.4)
        ax.set_xscale("log")
        ax.set_xticks(x, ["3", "6", "12", "25", "100"])
        ax.minorticks_off()
        ax.set_xlabel("Stays labelled per hospital (%)")
        ax.set_title(RNAME[r], color=INK)
    axs[2].text(100, S["iid"]["pos"] / S["iid"]["n"] + 0.012, "chance", color=GREY, fontsize=7, ha="right")
    axs[0].set_ylabel("AUPRC")
    axs[0].set_ylim(0.0, 0.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.4)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_budget.pdf"))
    plt.close(fig)


def fig_forest(S):
    comps = ["probe:jepa_avg3", "probe:raw", "pl:raw", "local_xgb:raw", "lp_local:raw", "cen_lr:raw",
             "cen_xgb:raw", "stu:jepa_cen", "stu:mae_avg3", "stu:con_avg3", "stu:jepa_avg"]
    priv = {"cen_lr:raw", "cen_xgb:raw", "stu:jepa_cen"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    yy = np.arange(len(comps))[::-1]
    for ax, f, t in zip(axs, ["0.03", "0.12"], ["3% labelled", "12% labelled"]):
        ax.axvline(0, color=INK2, lw=0.8)
        for j, (r, mk) in enumerate(zip(REGIMES, ["o", "s", "^"])):
            for i, b in enumerate(comps):
                p = pair(S, r, MAIN, b, f)
                if p is None:
                    continue
                yv = yy[i] + (1 - j) * 0.24
                ax.plot([p["lo"], p["hi"]], [yv, yv], color=C[j], lw=1.4, solid_capstyle="round")
                ax.plot(p["delta"], yv, mk, color=C[j], ms=4.5, mec="white", mew=0.6,
                        label=RNAME[r] if i == 0 else None)
        ax.set_title(t, color=INK)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(yy, [NAMES[b] + (" *" if b in priv else "") for b in comps])
    fig.supxlabel("AUPRC difference (FedJEPA-PL minus comparator); positive favours FedJEPA-PL", fontsize=8, y=0.075)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.99, 0.005, "* not privacy-preserving. Bars: 95% patient-level bootstrap CI.", fontsize=6.5,
             color=INK2, ha="right")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_forest.pdf"))
    plt.close(fig)


def probe_table(name):
    """Pooled AUPRC and pseudo-positive precision from probe_eval outputs."""
    from analyze import ap
    out = {}
    for r in REGIMES:
        files = sorted(glob.glob(os.path.join(RES, "probe", f"{name}_{r}_f*.npz")))
        ds = [np.load(f, allow_pickle=True) for f in files]
        y = np.concatenate([d["y"] for d in ds])
        P, Q = {}, {}
        for d in ds:
            for k, p in zip(d["keys"], d["P"]):
                P.setdefault(str(k), []).append(p)
            for k, v in d["plq"].item().items():
                Q.setdefault(k, []).append(v["prec_pos"])
        auc = {}
        for k, v in P.items():
            c, fr, dr = k.split("|")
            auc.setdefault((c, fr), []).append(ap(y, np.concatenate(v)))
        prec = {}
        for k, v in Q.items():
            c, fr, dr = k.split("|")
            prec.setdefault((c, fr), []).extend(v)
        out[r] = ({k: float(np.mean(v)) for k, v in auc.items()}, {k: float(np.nanmean(v)) for k, v in prec.items()})
    return out


def fig_rho(S):
    T = probe_table("rho3")
    rhos = [0.05, 0.1, 0.2, 0.3, 0.5]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True)
    for j, r in enumerate(REGIMES):
        auc, prec = T[r]
        ax = axs[0, j]
        for (rep, col, mk), lab in zip([("jepa_avg3", C[0], "o"), ("raw", C[2], "^")], ["FedJEPA", "Raw descriptors"]):
            for f, ls in [("0.03", "-"), ("0.12", "--")]:
                ax.plot(rhos, [prec[(f"{rep}:{x}", f)] for x in rhos], color=col, marker=mk, ms=4, ls=ls,
                        mec="white", mew=0.6, label=f"{lab}, {float(f) * 100:.0f}%")
        ax.set_title(RNAME[r], color=INK)
        ax.set_ylim(0.3, 1.0)
        ax = axs[1, j]
        st = {0.1: "stu0.1", 0.3: "stu0.3", 0.5: "stu"}
        ax.plot(list(st), [val(S, r, f"{st[x]}:jepa_avg3", "0.03") for x in st], color=C[0], marker="o", ms=4,
                mec="white", mew=0.6, label="FedJEPA-PL (raw-descriptor student)")
        ax.plot(rhos, [auc[(f"pl:jepa_avg3:{x}", "0.03")] for x in rhos], color=C[0], marker="o", ms=4, ls=":",
                mec="white", mew=0.6, label="FedJEPA self-training (same probe)")
        ax.plot(list(st), [val(S, r, f"{st[x]}:raw", "0.03") for x in st], color=C[2], marker="^", ms=4,
                mec="white", mew=0.6, label="Raw-PL")
        ax.axhline(val(S, r, "probe:jepa_avg3", "0.03"), color=GREY, lw=1, ls="--")
        ax.set_ylim(0.3, 0.5)
    axs[0, 0].set_ylabel("Pseudo-positive precision")
    axs[1, 0].set_ylabel("AUPRC, 3% labelled")
    axs[0, 0].legend(fontsize=6.5, loc="lower left")
    fig.supxlabel(r"Fraction of unlabelled stays pseudo-labelled, $\rho$", fontsize=8, y=0.075)
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_rho.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- tables
def fmt(v, best=False):
    if np.isnan(v):
        return "--"
    s = f"{v:.3f}"
    return f"\\textbf{{{s}}}" if best else s


def tab_main(S):
    groups = [
        ("Proposed", [MAIN]),
        ("Federated, privacy-preserving", ["probe:jepa_avg3", "pl:jepa_avg3", "probe:raw", "stu:raw", "ft:scratch",
                                           "ft:jepa_avg3", "plft:jepa_avg3"]),
        ("Each hospital alone", ["local_lr:raw", "local_xgb:raw", "lp_local:raw", "stuxgb:jepa_avg3"]),
        ("Label-free anomaly scores", ["iforest", "lof", "fedpca"]),
        ("Pooled at one site (not private)", ["cen_lr:raw", "cen_xgb:raw", "stu:jepa_cen"]),
    ]
    F = ["0.03", "0.12", "1.0"]
    private = [c for g, cs in groups[:4] for c in cs]
    L = [r"\begin{table}[!htbp]", r"\centering", r"\caption{Pooled out-of-fold AUPRC (mean of three label draws) by partition regime and label budget. Chance is 0.089. Bold: best privacy-preserving method in each column. Pseudo-labelling conditions are undefined when every stay is labelled (--). FedJEPA-PL-XGB is local XGBoost trained on each hospital's labels plus its FedJEPA pseudo-labels. Anomaly scores use no labels.}",
         r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
         r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{RNAME[r]}}}" for r in REGIMES) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3)),
         "Method & " + " & ".join(["3\\%", "12\\%", "100\\%"] * 3) + r" \\", r"\midrule"]
    best = {(r, f): max(val(S, r, c, f if c not in ("iforest", "lof", "fedpca") else "0") for c in private
                        if not np.isnan(val(S, r, c, f if c not in ("iforest", "lof", "fedpca") else "0")))
            for r in REGIMES for f in F}
    for g, cs in groups:
        L.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{g}}}}} \\")
        for c in cs:
            cells = []
            for r in REGIMES:
                for f in F:
                    if c in ("iforest", "lof", "fedpca"):  # label-free: one value per regime
                        cells.append(fmt(val(S, r, c, "0")) if f == F[0] else "")
                        continue
                    else:
                        v = val(S, r, c, f)
                    cells.append(fmt(v, best=(c in private and abs(v - best[(r, f)]) < 5e-4)))
            L.append(f"\\quad {NAMES[c]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MS, "tab_main.tex"), "w").write("\n".join(L) + "\n")


def tab_site(S):
    cs = [MAIN, "probe:jepa_avg3", "probe:raw", "stu:raw", "local_xgb:raw", "cen_xgb:raw"]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Discrimination and site-level performance at the 3\% budget: pooled AUROC, and AUPRC within each of the hospital test sets that contain both classes (mean over hospitals and worst hospital, averaged over draws).}",
         r"\label{tab:site}", r"\small", r"\begin{tabular}{llccc}", r"\toprule",
         r"Regime & Method & AUROC & Site AUPRC & Worst site \\", r"\midrule"]
    for r in REGIMES:
        for i, c in enumerate(cs):
            g = S[r]["summary"][f"{c}|0.03"]
            L.append(f"{RNAME[r] if i == 0 else ''} & {NAMES[c]} & {g['auroc']:.3f} & {g['site_auprc_mean']:.3f} & {g['site_auprc_min']:.3f} \\\\")
        if r != REGIMES[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MS, "tab_site.tex"), "w").write("\n".join(L) + "\n")


def tab_enc(S):
    """Pretext objective and aggregation strategy."""
    rows = [("Pretext (FedAvg, 3 local epochs)", [("JEPA", "jepa_avg3"), ("MAE", "mae_avg3"), ("Contrastive", "con_avg3")]),
            ("JEPA references", [("Pooled", "jepa_cen"), ("Local only", "jepa_loc")]),
            ("Aggregator (JEPA, 1 local epoch)", [("FedAvg", "jepa_avg"), ("FedProx", "jepa_prox"), ("FedAdam", "jepa_adam"),
                                                ("FedLN", "jepa_ln"), ("FedEMA", "jepa_ema")])]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Effect of the pretext objective, of collaboration and of the aggregator: AUPRC of the federated probe on each encoder and of the raw-descriptor student trained on its pseudo-labels, at the 3\% budget. The aggregator comparison used the shorter one-epoch schedule throughout. The local-only encoder has no federation-wide probe, so no student is defined.}",
         r"\label{tab:enc}", r"\small", r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{RNAME[r]}}}" for r in REGIMES) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(3)),
         "Encoder & " + " & ".join(["Probe", "Student"] * 3) + r" \\", r"\midrule"]
    for g, items in rows:
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{g}}}}} \\")
        for lab, rep in items:
            cells = []
            for r in REGIMES:
                cells += [fmt(val(S, r, f"probe:{rep}", "0.03")),
                          fmt(val(S, r, f"stu:{rep}", "0.03")) if rep != "jepa_loc" else "--"]
            L.append(f"\\quad {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MS, "tab_enc.tex"), "w").write("\n".join(L) + "\n")


def tab_plq(S):
    def q(r, rep, f, m):
        ks = [k for k in S[r]["plq"] if k.startswith(f"{rep}|{f}|")]
        return float(np.nanmean([S[r]["plq"][k][m] for k in ks]))

    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Quality of the pseudo-labels at $\rho=0.5$ (half of the unlabelled stays labelled): precision of pseudo-positives, negative predictive value of pseudo-negatives, share of unlabelled septic stays recovered, and AUPRC of the view-averaged score $\bar s$ over all unlabelled training stays. Unlabelled prevalence is 0.089.}",
         r"\label{tab:plq}", r"\small", r"\begin{tabular}{llccccc}", r"\toprule",
         r"Budget & Labeller & Precision & NPV & Recall & Score AUPRC \\", r"\midrule"]
    L[5] = r"\begin{tabular}{llcccc}"
    for f in ["0.03", "0.12"]:
        for i, (rep, lab) in enumerate([("jepa_avg3", "FedJEPA"), ("mae_avg3", "Fed-MAE"), ("con_avg3", "Fed-CL"),
                                        ("raw", "Raw descriptors"), ("jepa_cen", "Pooled JEPA")]):
            m = [np.mean([q(r, rep, f, k) for r in REGIMES]) for k in ("prec_pos", "npv_neg", "recall_pos", "auprc_unl")]
            L.append(f"{str(round(float(f) * 100)) + chr(92) + '%' if i == 0 else ''} & {lab} & " + " & ".join(f"{x:.3f}" for x in m) + r" \\")
        if f == "0.03":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    L[2] = L[2].replace("Unlabelled prevalence", "Values are averaged over the three regimes; unlabelled prevalence")
    open(os.path.join(MS, "tab_plq.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    S = load()
    fig_sites()
    fig_budget(S)
    fig_forest(S)
    fig_rho(S)
    tab_main(S)
    tab_site(S)
    tab_enc(S)
    tab_plq(S)
    print("written to", os.path.abspath(MS))
