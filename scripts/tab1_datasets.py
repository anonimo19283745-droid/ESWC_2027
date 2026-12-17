import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import DATASET_LABEL, DATASETS
from plotting import read_summary
from tables import write

dist = read_summary("descriptor_distributions.csv").set_index(["dataset", "descriptor"])
shares = read_summary("descriptor_shares.csv").set_index("dataset")
relations = read_summary("relation_stats.csv").groupby("dataset")["relation"].size()


def spread(ds, descriptor, nd):
    r = dist.loc[(ds, descriptor)]
    f = lambda v: "0" if v == 0 else f"{v:.{nd}f}"
    return f"{r['median']:.{nd}f} ({f(r.q1)}--{f(r.q3)})"


rows = [
    ("Entities", [f"{shares.loc[d, 'n_entities']:,}" for d in DATASETS]),
    ("Relations", [str(relations[d]) for d in DATASETS]),
    ("Degree", [spread(d, "deg", 0) for d in DATASETS]),
    ("Relational diversity", [spread(d, "rel_div", 0) for d in DATASETS]),
    ("Local density", [spread(d, "clust", 2) for d in DATASETS]),
    (r"Twins ($\ge 1$)", [rf"{100 * shares.loc[d, 'twins_ge_1']:.0f}\%" for d in DATASETS]),
    ("Many ($> 0.5$)", [rf"{100 * shares.loc[d, 'many_gt_0.5']:.0f}\%" for d in DATASETS]),
]
write("tab1_datasets", "lccc", [" & ".join(["", *(DATASET_LABEL[d] for d in DATASETS)]) + r" \\", r"\midrule",
                                *(" & ".join([name, *cells]) + r" \\" for name, cells in rows)])
