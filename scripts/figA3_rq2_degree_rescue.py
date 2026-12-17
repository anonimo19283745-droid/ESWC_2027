import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np

from config import ALL_MODELS, DATASET_LABEL, DATASETS
from plotting import MODEL_COLOR, MODEL_MARKER, TEXT_WIDTH_IN, grid, model_legend, read_summary, save
from rq2.common import DEG_CLASSES, MIN_CLASS_SIZE

HEIGHT = 1.85
LABELS = [c[0] for c in DEG_CLASSES]


def size(v: int) -> str:
    return f"{v:,}" if v < 1000 else f"{v / 1000:.1f}k"


df = read_summary("rq2_degree_classes.csv")
fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, HEIGHT), sharex="col", sharey="row",
                         gridspec_kw=dict(hspace=0.12, wspace=0.08))
dodge = {m: (i - (len(ALL_MODELS) - 1) / 2) * 0.07 for i, m in enumerate(ALL_MODELS)}
for ax, ds in zip(axes, DATASETS):
    d = df[df["dataset"] == ds]
    n = d.drop_duplicates("class").set_index("class")["n"].reindex(LABELS).fillna(0).astype(int)
    labels = [c for c in LABELS if n[c] >= MIN_CLASS_SIZE]
    for m in ALL_MODELS:
        g = d[d["model"] == m].set_index("class").reindex(labels)
        ax.errorbar(np.arange(len(labels)) + dodge[m], g["rescue_pooled"],
                    yerr=[g["rescue_pooled"] - g["rescue_ci_low"], g["rescue_ci_high"] - g["rescue_pooled"]],
                    elinewidth=0.6, capsize=0.8, color=MODEL_COLOR[m], marker=MODEL_MARKER[m], markersize=3,
                    linewidth=1.0, markeredgecolor="white", markeredgewidth=0.3)
    ax.set_title(DATASET_LABEL[ds])
    ax.set_xticks(range(len(labels)), [f"{c.replace('-', '–')} ({size(n[c])})" for c in labels], fontsize=5.2,
                  rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlabel("degree class")
    ax.set_xlim(-0.5, len(labels) - 0.5)
    grid(ax)
axes[0].set_ylabel("pooled\nRescue", fontsize=6.5)
axes[0].set_ylim(0, 1.02)
fig.subplots_adjust(top=1 - 0.5 / HEIGHT)
model_legend(fig, ALL_MODELS, loc="lower center", y=1 - 0.27 / HEIGHT)
save(fig, "figA3_rq2_degree_rescue")
