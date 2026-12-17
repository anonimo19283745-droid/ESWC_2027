import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from matplotlib.lines import Line2D

from config import DATASET_LABEL, DATASETS, combinations
from plotting import INK, MODEL_COLOR, MODEL_MARKER, MODELS, dataset_panels, grid, model_legend, save, summary

fig, axes = dataset_panels()
for ds, m in combinations():
    s = summary(ds, m)["overlap_mean"]
    ks = sorted(int(k) for k in s)
    axes[ds].plot(ks, [s[str(k)] for k in ks], color=MODEL_COLOR[m], linewidth=1.2, marker=MODEL_MARKER[m],
                  markersize=3)
for ds, ax in axes.items():
    n = summary(ds, "TransE")["n_entities"]
    kk = np.geomspace(ks[0], ks[-1], 50)
    ax.plot(kk, kk / (n - 1), color=INK, linestyle="--", linewidth=1.0, zorder=5)
    ax.set_xscale("log")
    ax.set_title(DATASET_LABEL[ds])
    ax.set_xlabel("k'")
    ax.set_ylim(0, 1)
    grid(ax)
axes[DATASETS[0]].set_ylabel("mean Overlap@k'")
model_legend(fig, MODELS)
fig.legend(handles=[Line2D([], [], color=INK, linestyle="--", linewidth=1.0,
                           label="independent runs (k'/(|E|-1))")],
           loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.2))
save(fig, "figA2_overlap_curve")
