import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from config import SENSITIVITY, combinations
from plotting import entities, read_summary
from rq2.common import MIN_CLASS_SIZE

KEY = ["dataset", "model"]


def show(label, value):
    if isinstance(value, pd.Series):
        value = ", ".join(f"{'/'.join(k) if isinstance(k, tuple) else k} {v:.3f}" for k, v in value.items())
    print(f"  {label}: {value}")


def names(mask):
    return ", ".join("/".join(k) for k in mask.index[mask]) or "none"


s = read_summary("rq1_summary.csv").set_index(KEY)
macd = read_summary("rq1_macd.csv").set_index(KEY)
med = pd.DataFrame({k: entities(*k)[["overlap@10", "drift"]].median() for k in combinations()}).T
med.index.names = KEY
lp = (s.index.get_level_values("model") != "RDF2Vec") & (s.index.get_level_values("dataset") != "WN18RR")

print("RQ1")
show("median Overlap@10 on WN18RR", med["overlap@10"].xs("WN18RR"))
show("combinations with mean CKA above the median Overlap@10", int((s["cka"] > med["overlap@10"]).sum()))
least = med["overlap@10"].sort_values().index[:5]
show("five lowest median Overlap@10", med.loc[least, "overlap@10"])
show("combinations with median Drift above 1", names(med["drift"] > 1))
show("their median MACD", macd.loc[least, "macd_union_median"])
show("their pooled Rescue", s.loc[least, "rescue_t1"])
rho = macd["spearman_macd_drift"]
show("Spearman MACD-Drift of at least 0.95", rho[rho >= 0.95])
show("Spearman MACD-Drift of the others (min, median, max)",
     " ".join(f"{v:.2f}" for v in rho[rho < 0.95].quantile([0, 0.5, 1])))
show("pooled Rescue on WN18RR", s["rescue_t1"].xs("WN18RR"))
show("pooled Rescue on WN18RR at 2 tau", s["rescue_t2"].xs("WN18RR"))
show("pooled Rescue of the LP models on FB15k-237 and CoDEx-S", s.loc[lp, "rescue_t1"])
show("of which above 0.5", f"{int((s.loc[lp, 'rescue_t1'] > 0.5).sum())} of {int(lp.sum())}")
show("pooled Rescue above 0.90 at 2 tau", names(s["rescue_t2"] > 0.9))
gap = s["reg_beta_crowd"].abs() - s["reg_beta_drift"].abs()
show("|beta Crowd| > |beta Drift cons| by more than 0.01", int((gap > 0.01).sum()))
show("other combinations", names(gap <= 0.01))
show("beta Drift cons with a confidence interval including 0", names(s["reg_beta_drift_hi"] >= 0))
show("positive Spearman Overlap@10-Drift cons", int((s["reg_rho_overlap_drift"] > 0).sum()))
show("negative Spearman Crowd@10-Drift cons", int((s["reg_rho_crowd_drift"] < 0).sum()))

print("RQ2")
coef = read_summary("rq2_coefficients.csv")
twins = coef[(coef.outcome == "overlap_mean") & (coef.predictor == "twins_0.5")]
show("Twins coefficient on Overlap@10 significantly positive", f"{int((twins.ci_low > 0).sum())} of {len(twins)}")
show("median Twins coefficient on WN18RR", f"{twins[twins.dataset == 'WN18RR'].coef.median():.2f}")
theta = pd.read_csv(SENSITIVITY / "theta_coefficients.csv")
theta = theta[(theta.outcome == "overlap_mean") & (theta.predictor == "twins")]
for t, g in theta.groupby("theta"):
    show(f"theta {t:g}: Twins coefficient significantly positive", f"{int((g.ci_low > 0).sum())} of {len(g)}")
r2 = read_summary("rq2_r2.csv").groupby(["outcome", "dataset"])["r2"].median()
show("median R2 per dataset (min, max)", f"{r2.min():.2f} {r2.max():.2f}")
cl = read_summary("rq2_twins_classes.csv")
cl = cl[cl.n >= MIN_CLASS_SIZE].sort_values("class_order").groupby(KEY)["rescue_pooled"].agg(["first", "last"])
show("pooled Rescue higher in the highest Twins class than without twins", f"{int((cl['last'] > cl['first']).sum())} of {len(cl)}")
deg = read_summary("rq2_degree_classes.csv")
deg = deg[deg.n >= MIN_CLASS_SIZE].set_index(KEY).sort_values("class_order")
for k in (("WN18RR", "DistMult"), ("WN18RR", "ComplEx"), ("FB15k-237", "TransE"), ("FB15k-237", "RotatE")):
    show(f"pooled Rescue by degree class, {'/'.join(k)}", " ".join(f"{v:.2f}" for v in deg.loc[[k], "rescue_pooled"]))
auc = read_summary("rq3_auroc.csv")
show("median Spearman between two models", read_summary("rq2_cross_model.csv").groupby("dataset")["rho"].median())
show("median self-agreement", auc[auc.score == "two_runs"].groupby("dataset")["rho"].median())

print("RQ3")
w = auc.pivot(index=KEY, columns="score", values="auroc")
show("one run better than degree", f"{int((w.one_run_band > w.graph_degree).sum())} of {len(w)}")
show("one run worse than two runs", f"{int((w.one_run_band < w.two_runs).sum())} of {len(w)}")
share = auc[auc.score == "two_runs"].set_index(KEY).eval("n_pos / n")
show("share of unstable entities (median, max)", f"{share.median():.3f} {share.max():.3f}")
core = pd.read_csv(SENSITIVITY / "delta_stable_core.csv")
delta = pd.read_csv(SENSITIVITY / "delta_auroc.csv")
for d, g in core.groupby("delta"):
    show(f"delta {d:g}: median AUROC", delta[delta.delta == d].groupby("dataset")["auroc"].median())
    show(f"delta {d:g}: median core retention", g.groupby("dataset")["core_retention"].median())
    show(f"delta {d:g}: core above margin, core above top-m",
         f"{int((g.core_retention > g.margin_retention).sum())}, {int((g.core_retention > g.topm_retention).sum())} of {len(g)}")
main = core[core.delta == 0.5].set_index(KEY)
show("core retention below 0.70", main.core_retention[main.core_retention < 0.7])
show("cosine changes less for core than for margin", f"{int((macd.macd_core_median < macd.macd_margin_median).sum())} of {len(macd)}")
