"""figures for the report from results_h26/ (run run_experiments.py first)"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results_h26"
ORDER = ["MCTS", "Greedy", "FixedRoutine", "Random"]
COLOR = {"MCTS": "#257de0", "Greedy": "#f47230", "FixedRoutine": "#00b894", "Random": "#f2a600"}
TEXT, GRID = "#222222", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT})
df = pd.read_csv(f"{d}/episodes.csv")

# fig 1: mean cumulative reward per policy (+/- 1 standard error), labelled bars
g = df.groupby("policy")["total_reward"]
m, se = g.mean().reindex(ORDER), g.sem().reindex(ORDER)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(ORDER, m, yerr=se, color=[COLOR[p] for p in ORDER], width=0.6,
       edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT, "lw": 1, "capsize": 3})
for i, (v, e) in enumerate(zip(m, se)):  # label sits past the error bar, never on it
    ax.text(i, v + (e + 0.4 if v >= 0 else -(e + 0.4)), f"{v:.1f}", ha="center",
            va="bottom" if v >= 0 else "top", color=TEXT, fontsize=9)
ax.margins(y=0.12)
ax.axhline(0, color="#999999", lw=1)
ax.set_ylabel("Mean cumulative reward")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.set_title(f"Cumulative reward by policy (6 personas x {df.seed.nunique()} seeds)", fontsize=10, color=TEXT)
fig.tight_layout(); fig.savefig(f"{d}/fig_reward.png", dpi=200)

# fig 2: porosity belief error over wash days (|P(high porosity) - truth|), lower = better
traj = np.load(f"{d}/porosity_error_traj.npy", allow_pickle=True).item()
fig, ax = plt.subplots(figsize=(5, 3.2))
for p in ORDER:
    arr = np.concatenate([v for (pers, pol), v in traj.items() if pol == p])
    ax.plot(arr.mean(axis=0), color=COLOR[p], lw=2, label=p)
ax.set_xlabel("Wash day"); ax.set_ylabel("Porosity belief error")
ax.set_ylim(0, 0.6); ax.grid(color=GRID); ax.set_axisbelow(True)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=9)
ax.set_title("How well each policy's belief identifies porosity", fontsize=10, color=TEXT)
fig.tight_layout(); fig.savefig(f"{d}/fig_porosity.png", dpi=200)
print("saved figures to", d)

# fig 3: how often each policy chose each action (stacked bars)
ACTS = ["n_deep_condition", "n_protein_treatment", "n_clarify", "n_stretch_test"]
LABELS = ["Deep condition", "Protein", "Clarify", "Stretch test"]
ACOL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
counts = df.groupby("policy")[ACTS].mean().reindex(ORDER)
fig, ax = plt.subplots(figsize=(5, 3.2)); left = np.zeros(len(ORDER))
for a, lab, c in zip(ACTS, LABELS, ACOL):
    ax.barh(ORDER, counts[a], left=left, color=c, label=lab, edgecolor="white", linewidth=2, height=0.6)
    for i, (x, w) in enumerate(zip(left, counts[a])):
        if w >= 2: ax.text(x + w / 2, i, f"{w:.0f}", ha="center", va="center", color="white", fontsize=8)
    left += counts[a].values
ax.invert_yaxis(); ax.set_xlabel(f"Average times chosen per run ({len(traj[next(iter(traj))][0]) - 1} wash days)")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
ax.set_title("How often each policy chose each action", fontsize=10, color=TEXT)
fig.tight_layout(); fig.savefig(f"{d}/fig_actions.png", dpi=200)
print("saved action figure")
