from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from config import SUMMARIES, combo_file, lost_ranks_file, pairs_file, save_csv, summary_file
from rq1 import load
from rq1.measures import K, compute_rq1
from rq1.regression import rank_regression


def run_one(dataset: str, model: str, force: bool = False) -> dict:
    summary_path = summary_file(dataset, model)
    if summary_path.exists() and not force:
        print(f"[skip] {dataset} {model}")
        return json.loads(summary_path.read_text())
    t0 = time.time()
    print(f"[run] {dataset} {model}: loading", flush=True)
    runs = load.load_runs(dataset, model)
    print(f"[run] {dataset} {model}: {runs[0].shape}, computing", flush=True)
    res = compute_rq1(runs)

    ent_ids = load.train_entities(dataset)
    id2ent = {v: k for k, v in load.entity2id(dataset).items()}
    df = pd.DataFrame({"entity_id": ent_ids, "entity": [id2ent[i] for i in ent_ids]})
    for q, kp in enumerate(res.k_primes):
        df[f"overlap@{kp}"] = res.overlap[:, :, q].mean(1)
    df["drift"] = res.drift.mean(1)
    df["drift_cap"] = _nanmean_rows(res.drift_cap)
    df["n_pairs_cap"] = (~np.isnan(res.drift_cap)).sum(1)
    df["drift_cons"] = res.drift_cons.mean(1)
    lost = res.lost_ranks > 0
    df["n_lost"] = lost.sum((1, 2))
    df["median_lost_rank"] = _nanmedian_rows(np.where(lost, res.lost_ranks, np.nan).reshape(len(df), -1))
    pooled = {}
    for q, m in enumerate(res.tau_mults):
        num, den = res.rescue_counts(m)
        tag = _mtag(m)
        df[f"rescue_{tag}"] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        df[f"crowd_{tag}"] = res.crowd[:, q]
        pooled[tag] = float(num.sum() / den.sum()) if den.sum() else float("nan")
    save_csv(df, combo_file("measures", dataset, model))

    pairs = pd.DataFrame({"run_i": [load.SEEDS[i] for i, _ in res.pairs],
                          "run_j": [load.SEEDS[j] for _, j in res.pairs], "cka": res.cka})
    for q, kp in enumerate(res.k_primes):
        pairs[f"overlap@{kp}"] = res.overlap[:, :, q].mean(0)
    save_csv(pairs, pairs_file(dataset, model))

    reg = rank_regression(df[f"overlap@{K}"].to_numpy(), df["crowd_t1"].to_numpy(), df["drift_cons"].to_numpy())
    ranks_lost = res.lost_ranks[lost]
    ranks, counts = np.unique(ranks_lost, return_counts=True)
    save_csv(pd.DataFrame({"rank": ranks, "count": counts}), lost_ranks_file(dataset, model))
    summary = {
        "dataset": dataset, "model": model, "n_entities": len(df), "dim": int(runs[0].shape[1]),
        "k": K, "tau": res.tau,
        "rescue_pooled": pooled,
        "n_rescue_undefined": int((df["n_lost"] == 0).sum()),
        "cka_mean": float(res.cka.mean()), "cka_std": float(res.cka.std()),
        "overlap_mean": {kp: float(df[f"overlap@{kp}"].mean()) for kp in res.k_primes},
        "drift_mean": float(df["drift"].mean()), "drift_cap_mean": float(df["drift_cap"].mean()),
        "drift_cons_mean": float(df["drift_cons"].mean()),
        "crowd_median": {_mtag(m): float(df[f"crowd_{_mtag(m)}"].median()) for m in res.tau_mults},
        "lost_rank_quantiles": {str(q): float(np.quantile(ranks_lost, q)) for q in (0.25, 0.5, 0.75, 0.9)}
        if ranks_lost.size else {},
        "lost_within_2k": float((ranks_lost <= 2 * K).mean()) if ranks_lost.size else float("nan"),
        "regression": reg,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] {dataset} {model}: overlap@10={summary['overlap_mean'][K]:.3f} tau={res.tau:.3f} "
          f"rescue={pooled['t1']:.3f} cka={summary['cka_mean']:.3f} "
          f"beta crowd/drift={reg['beta_crowd']:.2f}/{reg['beta_drift']:.2f} ({time.time() - t0:.1f}s)", flush=True)
    return summary


def _mtag(m: float) -> str:
    return {0.5: "t05", 1.0: "t1", 2.0: "t2"}.get(m, f"t{m:g}")


def _nanmean_rows(a):
    with np.errstate(invalid="ignore"), _quiet():
        return np.nanmean(a, axis=1)


def _nanmedian_rows(a):
    with _quiet():
        return np.nanmedian(a, axis=1)


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def write_table():
    rows = []
    for ds, m in load.combinations():
        p = summary_file(ds, m)
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        row = {"dataset": ds, "model": m, "n_entities": s["n_entities"], "tau": s["tau"],
               "overlap@10": s["overlap_mean"][str(K)], "cka": s["cka_mean"], "cka_std": s["cka_std"],
               "drift": s["drift_mean"], "drift_cap": s["drift_cap_mean"], "drift_cons": s["drift_cons_mean"],
               "lost_within_2k": s["lost_within_2k"], "n_rescue_undefined": s["n_rescue_undefined"]}
        row.update({f"rescue_{t}": v for t, v in s["rescue_pooled"].items()})
        row.update({f"crowd_median_{t}": v for t, v in s["crowd_median"].items()})
        row.update({f"reg_{k}": v for k, v in s["regression"].items()})
        rows.append(row)
    save_csv(pd.DataFrame(rows), SUMMARIES / "rq1_summary.csv")
    print(f"[table] {len(rows)} combinations")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    todo = load.combinations() if a.all else [(a.dataset, a.model)]
    for ds, m in todo:
        run_one(ds, m, a.force)
    write_table()
