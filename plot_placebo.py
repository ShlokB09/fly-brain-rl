"""Figure for README: real wiring vs 100 random fixed wirings (Sections 4.24-4.25).

Reads the placebo CSVs and plots, per hemisphere, the spread of
"wiring minus fresh shuffle" on punished visual cues for 100 random fixed
wirings (gray), with the real connectome's value (blue line).
Run: python3.13 plot_placebo.py  ->  figures/placebo_punished_visual.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [
    ("Hemibrain", "placebo7_hemibrain_seeds6200-6219.csv"),
    ("Male CNS, left", "placebo7_malecns_left_seeds6000-6019.csv"),
    ("Male CNS, right", "placebo7_malecns_right_seeds6100-6119.csv"),
]
GRAY, BLUE, TEXT, TEXT2 = "#c3c3c3", "#257de0", "#191919", "#666666"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True, sharey=True)
bins = np.arange(-0.30, 0.13, 0.015)
for ax, (title, path) in zip(axes, PANELS):
    d = pd.read_csv(path)
    diff = (d.auc_nonodor_bad_w - d.auc_nonodor_bad_s).groupby(d.wiring).mean()
    real, plac = diff.loc[-1], diff.drop(-1).to_numpy()
    p = (1 + np.sum(np.abs(plac) >= abs(real))) / (len(plac) + 1)
    ax.hist(plac, bins=bins, color=GRAY, edgecolor="white", linewidth=1.5)
    ax.axvline(real, color=BLUE, linewidth=2)
    ax.axvline(0, color=TEXT2, linewidth=0.8, linestyle=":")
    left_side = real > -0.2  # put the label where the bars are not
    ax.text(real + (-0.006 if left_side else 0.006), ax.get_ylim()[1] * 0.92,
            f"real wiring\n{real:+.3f}\np = {p:.3f}",
            color=TEXT, fontsize=9, va="top", ha="right" if left_side else "left")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Punished visual cues:\nwiring minus fresh shuffle")
axes[0].set_ylabel("Random fixed wirings (of 100)")
fig.suptitle("Real KC→MBON wiring vs 100 random wirings with the same degrees (20 seeds each)",
             x=0.01, ha="left", color=TEXT, fontsize=11)
fig.text(0.01, -0.06, "Gray: 100 degree-preserving random wirings. Blue: real connectome. "
         "Empirical two-sided p. Only the male CNS right hemisphere falls outside the random range.",
         color=TEXT2, fontsize=8.5)
fig.tight_layout()
fig.savefig("figures/placebo_punished_visual.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved figures/placebo_punished_visual.png")
