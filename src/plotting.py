from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import (ALL_MODELS, DATASET_LABEL, DATASETS, FIGURES, K, SUMMARIES, combinations, combo_file,
                    summary_file)

MODELS = [m for m in ALL_MODELS if m != "RGCN"] + ["RGCN"]
DATASET_COLOR = {"WN18RR": "#2a78d6", "FB15k-237": "#eb6834", "codex-s": "#1baf7a"}
DATASET_MARKER = {"WN18RR": "o", "FB15k-237": "s", "codex-s": "^"}
MODEL_COLOR = dict(zip(ALL_MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                    "#e87ba4", "#008300", "#6250d6", "#e34948"]))
MODEL_MARKER = dict(zip(ALL_MODELS, ["o", "s", "^", "D", "v", "P", "X", "*"]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd7"
TEXT_WIDTH_IN = 12.2 / 2.54
BOX_W = 0.12
BOX_STEP = 0.22
PDF_METADATA = {"Creator": None, "Producer": None, "CreationDate": None}

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata=PDF_METADATA)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=200, metadata={"Software": None})
    plt.close(fig)
    print(f"figures/{name}.pdf, figures/{name}.png")


def summary(ds, m):
    return json.loads(summary_file(ds, m).read_text())


def entities(ds, m):
    return pd.read_csv(combo_file("measures", ds, m))


def xpos(m, ds, step=BOX_STEP):
    present = [d for d in DATASETS if (d, m) in combinations()]
    return MODELS.index(m) + (present.index(ds) - (len(present) - 1) / 2) * step


def grid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def box(ax, data, x, color, width=BOX_W):
    ax.boxplot([data], positions=[x], widths=width, showfliers=False, patch_artist=True,
               medianprops=dict(color=color, linewidth=1.3),
               whiskerprops=dict(color=color, linewidth=0.7), capprops=dict(color=color, linewidth=0.7),
               boxprops=dict(facecolor=color + "59", edgecolor=color, linewidth=0.7))


def rq1_panels(with_macd: bool, height: float, ratios, legend_y: float):
    fig, axes = plt.subplots(len(ratios), 1, figsize=(TEXT_WIDTH_IN, height), sharex=True,
                             gridspec_kw=dict(hspace=0.18, height_ratios=ratios))
    ax_o, ax_d = axes[0], axes[1]
    ax_m = axes[2] if with_macd else None
    ax_c, ax_r = axes[-2], axes[-1]
    for ds, m in combinations():
        df, s, x, col = entities(ds, m), summary(ds, m), xpos(m, ds), DATASET_COLOR[ds]
        box(ax_o, df[f"overlap@{K}"], x, col)
        ax_o.scatter([x], [s["cka_mean"]], marker="D", s=14, color=INK, zorder=4, linewidths=0)
        box(ax_d, df["drift"], x, col)
        ax_d.hlines(s["tau"], x - BOX_W / 2 - 0.02, x + BOX_W / 2 + 0.02, color=INK, linewidth=1.4, zorder=4)
        if with_macd:
            box(ax_m, pd.read_csv(combo_file("macd", ds, m), usecols=["macd_union"])["macd_union"].dropna(), x, col)
        box(ax_c, df["crowd_t1"], x, col)
        r = s["rescue_pooled"]
        ax_r.errorbar([x], [r["t1"]], yerr=[[r["t1"] - r["t05"]], [r["t2"] - r["t1"]]], fmt="o",
                      color=col, markersize=4, elinewidth=0.8, capsize=1.5, markeredgecolor="white",
                      markeredgewidth=0.4)
    ax_o.set_ylabel(f"Overlap@{K}")
    ax_o.set_ylim(0, 1.02)
    ax_d.set_ylabel("Drift (σ)")
    ax_d.set_yscale("log")
    if with_macd:
        ax_m.set_ylabel("MACD")
        ax_m.set_yscale("log")
        ax_r.set_yticks([0, 0.5, 1])
    ax_c.set_ylabel(f"Crowd@{K}")
    ax_c.set_yscale("symlog", linthresh=1)
    ax_c.set_ylim(bottom=0)
    ax_r.set_ylabel("pooled\nRescue")
    ax_r.set_ylim(0, 1.02)
    for a, lab in zip(axes, "abcde"):
        grid(a)
        a.set_ylabel(f"({lab}) " + a.get_ylabel())
        for b in np.arange(0.5, len(MODELS) - 0.5):
            a.axvline(b, color=GRID, linewidth=0.5, zorder=0)
    if with_macd:
        fig.align_ylabels(axes)
    ax_r.set_xticks(range(len(MODELS)), MODELS, rotation=25, ha="right", rotation_mode="anchor")
    ax_r.set_xlim(-0.5, len(MODELS) - 0.5)
    handles = [Patch(facecolor=DATASET_COLOR[d] + "59", edgecolor=DATASET_COLOR[d], label=DATASET_LABEL[d])
               for d in DATASETS]
    handles += [Line2D([], [], marker="D", color=INK, linestyle="none", markersize=3.5, label="CKA"),
                Line2D([], [], color=INK, linewidth=1.2, label="τ")]
    ax_o.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                bbox_to_anchor=(0.5, legend_y), handlelength=1.4, columnspacing=1.2)
    return fig


def dataset_panels(height=2.0):
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, height), sharey=True, gridspec_kw=dict(wspace=0.08))
    return fig, dict(zip(DATASETS, axes))


def model_legend(fig, models, markers=True, loc="upper center", y=1.1):
    handles = [Line2D([], [], color=MODEL_COLOR[m], marker=MODEL_MARKER[m] if markers else None,
                      markersize=3.5, linewidth=1.2, label=m) for m in models]
    fig.legend(handles=handles, loc=loc, ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=1.6, columnspacing=0.9)


def read_summary(name: str) -> pd.DataFrame:
    return pd.read_csv(SUMMARIES / name)
