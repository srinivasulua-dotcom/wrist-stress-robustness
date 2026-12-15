"""Figures for the manuscript (static, light background)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = sys.argv[1] if len(sys.argv) > 1 else "../results/main"
S = json.load(open(f"{res}/summary.json"))["cv"]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})

LABEL = {"HGB": "HGB", "HGB+EX": "HGB +EX", "HGB+EX-noACC": "HGB +EX, no ACC", "TwoStage-HGB": "HGB + motion veto", "F-Concat": "F-Concat", "F-Concat+MD": "F-Concat +MD",
         "F-Concat+EX": "F-Concat +EX", "F-Concat+MD+EX": "F-Concat +MD +EX",
         "F-Concat+MD+EX-noACC": "F-Concat +MD +EX, no ACC", "TwoStage-F-Concat+MD": "F-Concat +MD + motion veto",
         "F-QGate-noSQI+MD+EX": "F-QGate (no SQI) +MD +EX", "F-QGate+SQI+MD+EX": "F-QGate (SQI) +MD +EX",
         "Concat": "CNN-Concat", "Concat+MD+EX": "CNN-Concat +MD +EX"}
HANDLES_EX = lambda m: ("EX" in m) or ("TwoStage" in m)
order = [m for m in LABEL if f"{m}|full" in S]

# Figure 1: task AUROC vs exercise false-stress rate, per model (two aligned panels)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(order))[::-1]
for i, m in enumerate(order):
    col = ORANGE if HANDLES_EX(m) else BLUE
    for k, met in enumerate(["auroc", "ex_false_stress"]):
        v = S[f"{m}|full"][met]
        ps = np.array(v["per_subject"], float); ps = ps[~np.isnan(ps)]
        ci = 1.96 * ps.std(ddof=1) / np.sqrt(len(ps))
        ax[k].errorbar(v["mean"], y[i], xerr=ci, fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.5, capsize=0,
                       markeredgecolor="white", markeredgewidth=1)
        ax[k].text(v["mean"], y[i] + 0.28, f"{v['mean']:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax[0].set_yticks(y, [LABEL[m] for m in order])
ax[0].set_xlabel("AUROC, rest vs stress (higher is better)")
ax[1].set_xlabel("Exercise windows labelled stress (lower is better)")
ax[0].set_xlim(0.5, 0.9); ax[1].set_xlim(-0.02, 1.0)
for a in ax:
    a.grid(axis="x", color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(length=0)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Trained on stress session only"),
                    Line2D([], [], marker="o", ls="", color=ORANGE, label="Exercise handled (+EX negatives or motion veto)")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02))
fig.text(0.99, -0.06, "Mean over participants; bars are 95% CIs. All sensors present.", ha="right", fontsize=7, color=INK2)
fig.savefig(f"{res}/fig1_exercise_tradeoff.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{res}/fig1_exercise_tradeoff.pdf", bbox_inches="tight")

# Figure 2: AUROC per sensor condition for four models
conds = ["full", "no_temp", "no_eda", "eda_contact_loss", "no_bvp", "bvp_motion", "eda_acc_only", "bvp_acc_only"]
cl = {"full": "All\nsensors", "no_temp": "No\ntemp", "no_eda": "No\nEDA", "eda_contact_loss": "EDA\ncontact\nloss",
      "no_bvp": "No\nBVP", "bvp_motion": "BVP\nmotion\n(−3 dB)", "eda_acc_only": "EDA +\nACC\nonly", "bvp_acc_only": "BVP +\nACC\nonly"}
sel = [m for m in ["HGB+EX", "TwoStage-HGB", "F-Concat+MD+EX", "F-QGate+SQI+MD+EX"] if f"{m}|full" in S]
cols = [BLUE, ORANGE, AQUA, YELLOW]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(conds)); off = np.linspace(-0.27, 0.27, len(sel))
for j, m in enumerate(sel):
    vals = []
    for c in conds:
        v = S[f"{m}|{c}"]["auroc"]; ps = np.array(v["per_subject"], float); ps = ps[~np.isnan(ps)]
        vals.append((v["mean"], 1.96 * ps.std(ddof=1) / np.sqrt(len(ps))))
    vals = np.array(vals)
    ax.errorbar(x + off[j], vals[:, 0], yerr=vals[:, 1], fmt="o", ms=5, color=cols[j], elinewidth=1.2,
                markeredgecolor="white", markeredgewidth=0.8, label=LABEL[m])
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
ax.text(len(conds) - 0.5, 0.505, "chance", ha="right", va="bottom", fontsize=7, color=INK2)
ax.set_xticks(x, [cl[c] for c in conds], fontsize=8)
ax.set_ylabel("AUROC, rest vs stress")
ax.set_ylim(0.3, 0.95)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
fig.savefig(f"{res}/fig2_sensor_conditions.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{res}/fig2_sensor_conditions.pdf", bbox_inches="tight")

# Figure 3: in-domain exercise false-stress rate vs WESAD transfer AUROC
X = json.load(open(f"{res}/summary.json"))["xd"]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
pts = []
OFF = {"HGB": (8, 0), "F-Concat+MD": (8, 0), "Concat": (8, 0), "HGB+EX": (8, -6), "TwoStage-HGB": (8, 4),
       "HGB+EX-noACC": (30, -2), "F-Concat+MD+EX": (8, -4), "Concat+MD+EX": (8, 0)}
for m in OFF:
    if f"{m}|full" not in X:
        continue
    xm = S[f"{m}|full"]["ex_false_stress"]["mean"]; ym, ys = X[f"{m}|full"]["auroc"]
    col = ORANGE if HANDLES_EX(m) else BLUE
    ax.errorbar(xm, ym, yerr=ys, fmt="o", ms=7, color=col, markeredgecolor="white", markeredgewidth=1.2, elinewidth=1)
    pts.append((xm, ym, LABEL[m], OFF[m]))
for xm, ym, lab, off in pts:
    ax.annotate(lab, (xm, ym), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if off[0] > 10 else None)
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
ax.set_xlabel("Exercise windows labelled stress, PhysioNet CV (lower is better)")
ax.set_ylabel("AUROC on WESAD, trained on PhysioNet")
ax.set_xlim(-0.03, 1.05); ax.set_ylim(0.45, 0.92)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Exercise not handled"),
                   Line2D([], [], marker="o", ls="", color=ORANGE, label="Exercise handled")], frameon=False, loc="center right", fontsize=8)
fig.text(0.99, -0.03, "WESAD: mean ± SD over 3 seeds. Other models in table 3.", ha="right", fontsize=7, color=INK2)
fig.savefig(f"{res}/fig3_transfer_tradeoff.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{res}/fig3_transfer_tradeoff.pdf", bbox_inches="tight")
print("figures written")
