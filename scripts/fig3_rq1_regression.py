import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import DATASET_LABEL, DATASETS, K, combinations
from plotting import DATASET_COLOR, DATASET_MARKER, MODELS, MUTED, TEXT_WIDTH_IN, grid, save, summary, xpos

fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.9), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, key, title in ((axes[0], "crowd", f"Crowd@{K}"), (axes[1], "drift", "Drift (consensus)")):
    for ds, m in combinations():
        g = summary(ds, m)["regression"]
        b = g[f"beta_{key}"]
        ax.errorbar([xpos(m, ds)], [b], yerr=[[b - g[f"beta_{key}_lo"]], [g[f"beta_{key}_hi"] - b]],
                    fmt=DATASET_MARKER[ds], color=DATASET_COLOR[ds], markersize=3.5, elinewidth=0.8, capsize=1.2,
                    markeredgecolor="white", markeredgewidth=0.4)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.set_title(f"coefficient of {title}")
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(MODELS) - 0.5)
    grid(ax)
axes[0].set_ylabel("standardized β (rank Overlap@10)")
handles = [Line2D([], [], marker=DATASET_MARKER[d], color=DATASET_COLOR[d], linestyle="none", markersize=4,
                  label=DATASET_LABEL[d]) for d in DATASETS]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
save(fig, "fig3_rq1_regression")
