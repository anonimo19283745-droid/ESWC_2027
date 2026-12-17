import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from config import DATASET_LABEL, DATASETS, K, combinations, lost_ranks_file
from plotting import MODEL_COLOR, MODELS, MUTED, dataset_panels, grid, model_legend, save

fig, axes = dataset_panels()
for ds, m in combinations():
    counts = pd.read_csv(lost_ranks_file(ds, m))
    r = np.repeat(counts["rank"].to_numpy(), counts["count"].to_numpy())
    y = np.arange(1, r.size + 1) / r.size
    step = max(1, r.size // 4000)
    axes[ds].step(r[::step], y[::step], where="post", color=MODEL_COLOR[m], linewidth=1.1)
for ds, ax in axes.items():
    ax.set_xscale("log")
    ax.axvline(K, color=MUTED, linewidth=0.6, linestyle="--")
    ax.set_title(DATASET_LABEL[ds])
    ax.set_xlabel("rank in the other run")
    ax.set_xlim(K, None)
    ax.set_ylim(0, 1)
    grid(ax)
axes[DATASETS[0]].set_ylabel("share of lost neighbors")
model_legend(fig, MODELS, markers=False)
save(fig, "figA1_lost_rank_ecdf")
