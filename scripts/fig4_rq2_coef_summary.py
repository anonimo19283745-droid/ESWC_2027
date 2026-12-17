import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from config import DATASET_LABEL, DATASETS
from plotting import INK, MUTED, TEXT_WIDTH_IN, read_summary, save

PREDICTORS = {"deg": "Degree", "rel_div": "Rel. diversity", "clust": "Local density", "twins_0.5": "Twins",
              "many": "Many"}
OUTCOMES = {"overlap_mean": ("Overlap@10", "+: more stable"),
            "crowd_mean": ("Crowd@10", "+: more crowded"),
            "drift_cons": (r"Drift$^{\mathrm{cons}}$", "+: scores move more")}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#eb6834", "#ffffff", "#2a78d6"])
VMAX = 0.6

df = read_summary("rq2_coefficients.csv")
fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.7), sharey=True, gridspec_kw=dict(wspace=0.05))
for ax, (outcome, (head, sub)) in zip(axes, OUTCOMES.items()):
    med = np.full((len(PREDICTORS), 3), np.nan)
    for j, ds in enumerate(DATASETS):
        for i, p in enumerate(PREDICTORS):
            g = df[(df.outcome == outcome) & (df.dataset == ds) & (df.predictor == p)]
            v = med[i, j] = g.coef.median()
            strong = abs(v) > 0.72 * VMAX
            ax.text(j, i - 0.13, f"{v:.2f}".replace("0.", ".").replace("-", "−"), ha="center", va="center",
                    fontsize=6, color="white" if strong else INK)
            ax.text(j, i + 0.25, f"{(g.ci_low > 0).sum()}/{(g.ci_high < 0).sum()}", ha="center", va="center",
                    fontsize=4.4, color="white" if strong else MUTED)
    ax.imshow(med, cmap=DIVERGING, vmin=-VMAX, vmax=VMAX, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), [DATASET_LABEL[d] for d in DATASETS], fontsize=4.9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, len(PREDICTORS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"{head}\n({sub})", fontsize=6.5, pad=9, linespacing=1.1)
axes[0].set_yticks(range(len(PREDICTORS)), list(PREDICTORS.values()), fontsize=6.2)
save(fig, "fig4_rq2_coef_summary")
