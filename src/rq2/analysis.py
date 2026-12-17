from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations as icomb

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from config import SENSITIVITY, SUMMARIES, combinations, combo_file, descriptors_file, save_csv
from rq1.regression import _fit, _std_ranks
from rq2.common import (DATASETS, DEG_CLASSES, DESCRIPTORS, MODELS, N_BOOT, OUTCOMES, SEED, THETAS,
                        TWINS_CLASSES)

N_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
DELTAS = ("0.25", "0.5", "1")


def merged(ds: str, m: str) -> pd.DataFrame:
    pe = pd.read_csv(combo_file("rq2_rq3", ds, m), dtype={"entity": str})
    de = pd.read_csv(descriptors_file(ds), dtype={"entity": str}).drop(columns="entity")
    df = pe.merge(de, on="entity_id", how="inner", validate="one_to_one")
    assert len(df) == len(pe) == len(de)
    r1 = pd.read_csv(combo_file("measures", ds, m), usecols=["entity_id", "drift_cons"])
    df = df.merge(r1, on="entity_id", how="left", validate="one_to_one")
    assert df["drift_cons"].notna().all()
    return df


def with_bands(ds: str, m: str) -> pd.DataFrame:
    cols = ["entity_id"] + [f"crowd_r1_d{d}" for d in DELTAS]
    df = merged(ds, m).merge(pd.read_csv(combo_file("stable_core", ds, m), usecols=cols), on="entity_id",
                             how="left", validate="one_to_one")
    assert df[cols[1:]].notna().all().all()
    return df


def _joint_task(args):
    ds, m, outcome = args
    df = merged(ds, m)
    y = df[outcome].to_numpy(float)
    V = {c: df[c].to_numpy(float) for c in sorted(set(DESCRIPTORS) | {f"twins_{t:g}" for t in THETAS})}
    n = len(y)

    def predictors(theta):
        return [f"twins_{theta:g}" if p == "twins_0.5" else p for p in DESCRIPTORS]

    def fit_all(Ry, R):
        return {th: _fit(Ry, np.column_stack([R[p] for p in predictors(th)])) for th in THETAS}

    full = fit_all(_std_ranks(y), {c: _std_ranks(v) for c, v in V.items()})
    rng = np.random.default_rng(SEED)
    boots = {th: ([], []) for th in THETAS}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for th, (b, r2) in fit_all(_std_ranks(y[idx]), {c: _std_ranks(v[idx]) for c, v in V.items()}).items():
            boots[th][0].append(b)
            boots[th][1].append(r2)

    coef_rows, r2_rows = [], []
    for th in THETAS:
        beta, r2 = full[th]
        lo, hi = np.percentile(np.array(boots[th][0]), [2.5, 97.5], axis=0)
        for p, b, l, h in zip(predictors(th), beta, lo, hi):
            coef_rows.append({"dataset": ds, "model": m, "outcome": outcome, "theta": th,
                              "predictor": "twins" if p.startswith("twins") else p,
                              "coef": b, "ci_low": l, "ci_high": h})
        F = np.array(boots[th][1])
        r2_rows.append({"dataset": ds, "model": m, "outcome": outcome, "theta": th, "n": n, "r2": r2,
                        "r2_ci_low": np.percentile(F, 2.5), "r2_ci_high": np.percentile(F, 97.5)})
    return coef_rows, r2_rows


def regressions(pool):
    coef, r2 = [], []
    for c, r in pool.map(_joint_task, [(ds, m, o) for ds, m in combinations() for o in OUTCOMES]):
        coef += c
        r2 += r
    coef, r2 = pd.DataFrame(coef), pd.DataFrame(r2)
    main = coef[coef["theta"] == 0.5].drop(columns="theta")
    main["predictor"] = main["predictor"].replace("twins", "twins_0.5")
    save_csv(main, SUMMARIES / "rq2_coefficients.csv")
    save_csv(r2[r2["theta"] == 0.5].drop(columns="theta"), SUMMARIES / "rq2_r2.csv")
    key = ["dataset", "model", "outcome", "theta"]
    save_csv(coef.merge(r2[key + ["r2"]], on=key), SENSITIVITY / "theta_coefficients.csv")


def assign_class(v: np.ndarray, classes) -> np.ndarray:
    lab = np.full(len(v), None, dtype=object)
    for name, lo, hi in classes:
        sel = (v >= lo) if hi is None else (v >= lo) & (v <= hi)
        lab[sel] = name
    return lab


def pooled_rescue_ci(num, den, n_boot=N_BOOT, seed=SEED):
    if len(num) == 0 or den.sum() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(num), len(num))
        d = den[idx].sum()
        vals[b] = num[idx].sum() / d if d else np.nan
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi


def _class_task(args):
    ds, m, kind = args
    df = merged(ds, m)
    var, classes = {"degree": ("deg", DEG_CLASSES), "twins": ("twins_0.5", TWINS_CLASSES)}[kind]
    lab = assign_class(df[var].to_numpy(float), classes)
    rows = []
    for i, (name, _, _) in enumerate(classes):
        sub = df[lab == name]
        r, rl, rh = pooled_rescue_ci(sub["rescue_num"].to_numpy(), sub["rescue_den"].to_numpy())
        rows.append({"dataset": ds, "model": m, "class": name, "class_order": i, "n": len(sub),
                     "median_overlap": sub["overlap_mean"].median() if len(sub) else np.nan,
                     "median_crowd": sub["crowd_mean"].median() if len(sub) else np.nan,
                     "median_drift_cons": sub["drift_cons"].median() if len(sub) else np.nan,
                     "rescue_pooled": r, "rescue_ci_low": rl, "rescue_ci_high": rh,
                     "rescue_den": int(sub["rescue_den"].sum())})
    return kind, rows


def entity_classes(pool):
    res = {"degree": [], "twins": []}
    for kind, rows in pool.map(_class_task, [(ds, m, k) for ds, m in combinations() for k in res]):
        res[kind] += rows
    for kind, rows in res.items():
        save_csv(pd.DataFrame(rows), SUMMARIES / f"rq2_{kind}_classes.csv")


def cross_model():
    rows = []
    for ds in DATASETS:
        models = [m for m in MODELS if (ds, m) in combinations()]
        data = {m: merged(ds, m)[["entity_id", "overlap_mean"]] for m in models}
        for a, b in icomb(models, 2):
            j = data[a].merge(data[b], on="entity_id", suffixes=("_a", "_b"))
            rows.append({"dataset": ds, "model_a": a, "model_b": b, "n_shared": len(j),
                         "rho": spearmanr(j["overlap_mean_a"], j["overlap_mean_b"]).statistic})
    save_csv(pd.DataFrame(rows), SUMMARIES / "rq2_cross_model.csv")


def auroc(score, label):
    label = label.astype(bool)
    p, q = label.sum(), (~label).sum()
    r = rankdata(score)
    return (r[label].sum() - p * (p + 1) / 2) / (p * q)


def _evaluate(pred, y, label, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    br, ba = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        br[b] = spearmanr(pred[idx], y[idx]).statistic
        ba[b] = auroc(-pred[idx], label[idx])
    rlo, rhi = np.percentile(br, [2.5, 97.5])
    alo, ahi = np.percentile(ba, [2.5, 97.5])
    return {"rho": spearmanr(pred, y).statistic, "rho_ci_low": rlo, "rho_ci_high": rhi,
            "auroc": auroc(-pred, label), "auroc_ci_low": alo, "auroc_ci_high": ahi,
            "n": n, "n_pos": int(label.sum())}


def _detection_task(args):
    ds, m = args
    df = with_bands(ds, m)
    y = df["overlap_target"].to_numpy(float)
    label = y <= np.percentile(y, 25)
    key = {"dataset": ds, "model": m}
    bands = {d: _evaluate(-1.0 * df[f"crowd_r1_d{d}"].to_numpy(float), y, label) for d in DELTAS}
    scores = {"graph_degree": _evaluate(df["deg"].to_numpy(float), y, label), "one_run_band": bands["0.5"],
              "two_runs": _evaluate(df["overlap_r1r2"].to_numpy(float), y, label)}
    return ([{**key, "score": s, **v} for s, v in scores.items()],
            [{**key, "delta": float(d), **v} for d, v in bands.items()])


def detection(pool):
    main, sens = [], []
    for a, b in pool.map(_detection_task, combinations()):
        main += a
        sens += b
    save_csv(pd.DataFrame(main), SUMMARIES / "rq3_auroc.csv")
    save_csv(pd.DataFrame(sens), SENSITIVITY / "delta_auroc.csv")


STEPS = ("regressions", "classes", "cross_model", "detection")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=STEPS)
    a = ap.parse_args()
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for step in (a.only,) if a.only else STEPS:
            {"regressions": lambda: regressions(pool), "classes": lambda: entity_classes(pool),
             "cross_model": cross_model, "detection": lambda: detection(pool)}[step]()
            print(f"[done] {step}", flush=True)
