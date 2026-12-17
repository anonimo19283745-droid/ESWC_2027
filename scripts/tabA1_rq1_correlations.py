import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import ALL_MODELS, DATASET_LABEL, DATASETS
from plotting import read_summary
from tables import num, write

COLUMNS = ["reg_rho_crowd_drift", "reg_rho_overlap_crowd", "reg_rho_overlap_drift"]

df = read_summary("rq1_summary.csv").set_index(["dataset", "model"])
lines = ["& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DATASET_LABEL[d]}}}" for d in DATASETS) + r" \\",
         "Model & " + " & ".join([r"$\rho_{CD}$ & $\rho_{OC}$ & $\rho_{OD}$"] * 3) + r" \\", r"\midrule"]
for m in ALL_MODELS:
    cells = [num(df.loc[(d, m), c]) if (d, m) in df.index else "--" for d in DATASETS for c in COLUMNS]
    lines.append(" & ".join([m, *cells]) + r" \\")
write("tabA1_rq1_correlations", "l" + "ccc" * 3, lines)
