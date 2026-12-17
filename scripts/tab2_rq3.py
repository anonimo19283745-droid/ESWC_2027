import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import DATASET_LABEL, DATASETS
from plotting import read_summary
from tables import write

SCORES = {"graph_degree": "(1) Graph only (degree)", "one_run_band": "(2) One run (band size)",
          "two_runs": "(3) Two runs"}

auroc = read_summary("rq3_auroc.csv").groupby(["score", "dataset"])["auroc"].median()
core = read_summary("rq3_stable_core.csv").groupby("dataset").median(numeric_only=True)
pct = lambda v: rf"{100 * v:.0f}\%"
rows = [(label, [f"{auroc[s, d]:.2f}" for d in DATASETS]) for s, label in SCORES.items()]
rows += [("Stable core (size)", [f"{pct(core.core_retention[d])} ({pct(core.core_share[d])})" for d in DATASETS]),
         ("Margin", [pct(core.margin_retention[d]) for d in DATASETS]),
         ("Top-$m$ ($m$)", [f"{pct(core.topm_retention[d])} ({core.topm_m[d]:.1f})" for d in DATASETS])]
lines = [" & ".join([name, *cells]) + r" \\" for name, cells in rows]
write("tab2_rq3", "lccc", [" & ".join(["", *(DATASET_LABEL[d] for d in DATASETS)]) + r" \\", r"\midrule",
                           *lines[:3], r"\midrule", *lines[3:]])
