"""Figures of the JHIR manuscript, from the aggregate analysis files only.

Run from the repository root:  python manuscript_jhir/scripts/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "manuscript_jhir", "figures")
os.makedirs(OUT, exist_ok=True)
R = {0: json.load(open(os.path.join(ROOT, "eicu", "results_backup", "analysis_eicu_h0_ftx.json"))),
     6: json.load(open(os.path.join(ROOT, "eicu", "results_backup", "analysis_eicu_h6_ftx.json")))}

INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

# Validated default categorical slots, in fixed order; the non-private reference is a neutral gray.
SERIES = [("FedJEPA-PL", "#257de0", "-"), ("Fed-TCN", "#f47230", "-"), ("Fed-CL-PL", "#00b894", "-"),
          ("Fed-LR", "#f2a600", "-"), ("Pooled-XGB", "#7a7a7a", "--")]
MARK = {"FedJEPA-PL": "o", "Fed-TCN": "s", "Fed-CL-PL": "^", "Fed-LR": "D", "Pooled-XGB": "v"}
FR = [0.01, 0.03, 0.06, 0.12, 0.25, 1.0]


def get(h, K, fr, m, met):
    for s in R[h]["summary"]:
        if str(s["K"]) == str(K) and s["frac"] == fr and s["method"] == m:
            v = s.get(met)
            return v if isinstance(v, dict) else None


# ---- Figure 2: performance against label budget -----------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.0), sharex=True)
for c, h in enumerate((0, 6)):
    for r, (met, ylab) in enumerate((("auprc", "eICU AUPRC"), ("ext_auroc", "MIMIC-IV AUROC (external)"))):
        ax = axes[r, c]
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for name, col, ls in SERIES:
            pts = [(f * 100, get(h, "all", f, name, met)) for f in FR]
            pts = [(x, v) for x, v in pts if v]
            xs = [x for x, _ in pts]
            ax.fill_between(xs, [v["ci95"][0] for _, v in pts], [v["ci95"][1] for _, v in pts], color=col, alpha=0.15, lw=0)
            ax.plot(xs, [v["mean"] for _, v in pts], ls, color=col, lw=2 if name == "FedJEPA-PL" else 1.4,
                    marker=MARK[name], ms=5, mec="white", mew=0.8, label=name, zorder=3 if name == "FedJEPA-PL" else 2)
        ax.axvline(3, color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 6, 12, 25, 100])
        ax.set_xticklabels(["1", "3", "6", "12", "25", "100"])
        ax.set_xticks([], minor=True)
        ax.text(0.02, 0.97, "abcd"[2 * r + c], transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="top")
        if r == 1:
            ax.set_xlabel("Labelled stays per hospital (%)")
        if c == 0:
            ax.set_ylabel(ylab)
for r in range(2):  # shared y range per row so the horizons compare directly
    lo = min(axes[r, c].get_ylim()[0] for c in range(2))
    hi = max(axes[r, c].get_ylim()[1] for c in range(2))
    for c in range(2):
        axes[r, c].set_ylim(lo, hi)
for c in range(2):
    axes[0, c].text(3.15, axes[0, c].get_ylim()[1], "primary\nbudget", fontsize=8, color=INK2, va="top")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, [x if x != "Pooled-XGB" else "Pooled-XGB (non-private)" for x in l_], loc="lower center",
           ncol=5, frameon=False, fontsize=8, columnspacing=1.2, handletextpad=0.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_budget.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: primary comparison by federation size ------------------------------------
fig, ax = plt.subplots(figsize=(4.6, 2.6))
rows = ["all", "5", "10", "20"]
labels = ["All units (primary)", "K = 5", "K = 10", "K = 20"]
for i, key in enumerate(rows):
    for j, (h, col) in enumerate(((0, "#257de0"), (6, "#f47230"))):
        p = R[h]["primary"]
        c = p["all_K"] if key == "all" else p["by_K"][key]
        y = len(rows) - 1 - i + (0.12 if j == 0 else -0.12)
        ax.plot(c["ci95"], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(c["mean"], y, "o" if j == 0 else "s", color=col, ms=6, mec="white", mew=1, label=f"Horizon {h} h" if i == 0 else None)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(labels[::-1])
ax.axhline(2.5, color=GRID, lw=0.8)
ax.set_xlabel("FedJEPA-PL minus Fed-TCN, eICU AUPRC at 3%\n(mean and 95% CI; right of zero favours FedJEPA-PL)")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_primary.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
