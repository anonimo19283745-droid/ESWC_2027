from __future__ import annotations

import argparse
import time
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from config import SUMMARIES, combo_file, save_csv
from rq1 import load
from rq1.measures import (K, _device, consensus_topk, neighborhoods, normalize_rows, pair_sets,
                          set_means, standardized_scores)

DELTA = 0.5
PAIR_COLS = ("macd_union", "macd_shared", "macd_cons", "drift", "overlap@10", "delta_mu", "delta_sigma")
ENTITY_COLS = ["entity", "macd_union", "macd_shared", "macd_cons", "drift", "delta_mu", "delta_sigma",
               "overlap@10", "macd_core", "macd_margin"]


def batch_macd(zs, ss, mus, sds, k: int = K, delta: float = DELTA) -> dict:
    B = zs[0].shape[0]
    dev = zs[0].device
    tops, zk, ranks0 = neighborhoods(zs, k, k)
    pairs = list(combinations(range(len(zs)), 2))
    out = {c: torch.full((B, len(pairs)), float("nan"), device=dev) for c in PAIR_COLS}
    core = torch.zeros((B, 2), device=dev)
    margin = torch.zeros((B, 2), device=dev)
    for p, (i, j) in enumerate(pairs):
        ti, tj, _, _, shared, only_j = pair_sets(tops, ranks0, i, j, k)
        out["macd_union"][:, p], out["macd_shared"][:, p] = set_means(ss[i], ss[j], ti, tj, shared, only_j, k)
        out["drift"][:, p], _ = set_means(zs[i], zs[j], ti, tj, shared, only_j, k)
        out["overlap@10"][:, p] = shared.sum(1).float() / k
        cons = consensus_topk(zs, i, j, k)
        if cons is not None:
            out["macd_cons"][:, p] = (ss[i].gather(1, cons) - ss[j].gather(1, cons)).abs().mean(1)
        out["delta_mu"][:, p] = (mus[i] - mus[j]).abs()
        out["delta_sigma"][:, p] = (sds[i] - sds[j]).abs()
        for r, s, t in ((i, j, ti), (j, i, tj)):
            d = (ss[r].gather(1, t) - ss[s].gather(1, t)).abs()
            is_core = (zs[r].gather(1, t) > (zk[r] + delta)[:, None]).float()
            core += torch.stack([(d * is_core).sum(1), is_core.sum(1)], 1)
            margin += torch.stack([(d * (1 - is_core)).sum(1), (1 - is_core).sum(1)], 1)
    res = {c: v.cpu().numpy() for c, v in out.items()}
    res["core"], res["margin"] = core.cpu().numpy(), margin.cpu().numpy()
    return res


def compute_macd(runs, batch_size: int = 512, k: int = K, delta: float = DELTA) -> dict:
    dev = _device()
    xs = [normalize_rows(torch.as_tensor(r, dtype=torch.float32, device=dev)) for r in runs]
    n = xs[0].shape[0]
    parts = []
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        cols = torch.arange(b0, b1, device=dev)
        st = [standardized_scores(x[b0:b1], x, cols, return_stats=True) for x in xs]
        parts.append(batch_macd([t[0] for t in st], [t[1] for t in st], [t[2] for t in st],
                                [t[3] for t in st], k, delta))
        del st
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}


def entity_table(ds: str, m: str, res: dict) -> pd.DataFrame:
    ids = load.train_entities(ds)
    id2ent = {v: kk for kk, v in load.entity2id(ds).items()}
    df = pd.DataFrame({"dataset": ds, "model": m, "entity": [id2ent[i] for i in ids]})
    with np.errstate(invalid="ignore"), _quiet():
        for c in PAIR_COLS:
            df[c] = np.nanmean(res[c], axis=1)
        df["macd_core"] = np.where(res["core"][:, 1] > 0, res["core"][:, 0] / res["core"][:, 1], np.nan)
        df["macd_margin"] = np.where(res["margin"][:, 1] > 0, res["margin"][:, 0] / res["margin"][:, 1], np.nan)
    return df


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def checks(ds: str, m: str, res: dict, df: pd.DataFrame) -> dict:
    old = pd.read_csv(combo_file("measures", ds, m))
    vals = np.concatenate([res[c][~np.isnan(res[c])] for c in ("macd_union", "macd_shared", "macd_cons")])
    return {"macd_min": float(vals.min()), "macd_max": float(vals.max()),
            "max_abs_diff_drift": float(np.abs(df["drift"].to_numpy() - old["drift"].to_numpy()).max()),
            "max_abs_diff_overlap": float(np.abs(df["overlap@10"].to_numpy() - old["overlap@10"].to_numpy()).max())}


def summarize(df: pd.DataFrame, chk: dict) -> dict:
    u = df["macd_union"]
    q1, q3 = u.quantile([0.25, 0.75])
    return {"dataset": df["dataset"].iat[0], "model": df["model"].iat[0], "n_entities": len(df),
            "macd_union_median": u.median(), "macd_union_q1": q1, "macd_union_q3": q3, "macd_union_iqr": q3 - q1,
            "macd_shared_median": df["macd_shared"].median(), "macd_cons_median": df["macd_cons"].median(),
            "spearman_macd_drift": spearmanr(u, df["drift"]).statistic,
            "spearman_macd_overlap": spearmanr(u, df["overlap@10"]).statistic,
            "spearman_drift_overlap": spearmanr(df["drift"], df["overlap@10"]).statistic,
            "delta_mu_median": df["delta_mu"].median(), "delta_sigma_median": df["delta_sigma"].median(),
            "spearman_macd_dmu": spearmanr(u, df["delta_mu"]).statistic,
            "spearman_macd_dsigma": spearmanr(u, df["delta_sigma"]).statistic,
            "macd_core_median": df["macd_core"].median(), "macd_margin_median": df["macd_margin"].median(),
            "share_entities_with_core": float(df["macd_core"].notna().mean()),
            **chk}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    a = ap.parse_args()
    todo = load.combinations() if a.all else [(a.dataset, a.model)]
    summ = []
    for ds, m in todo:
        t0 = time.time()
        res = compute_macd(load.load_runs(ds, m))
        df = entity_table(ds, m, res)
        chk = checks(ds, m, res, df)
        assert 0 <= chk["macd_min"] and chk["macd_max"] <= 2, chk
        save_csv(df[ENTITY_COLS], combo_file("macd", ds, m))
        summ.append(summarize(df, chk))
        print(f"[done] {ds} {m}: MACD median {summ[-1]['macd_union_median']:.4f}, "
              f"rho(MACD,Drift) {summ[-1]['spearman_macd_drift']:+.2f}, drift diff {chk['max_abs_diff_drift']:.1e}, "
              f"overlap diff {chk['max_abs_diff_overlap']:.1e} ({time.time() - t0:.0f}s)", flush=True)
    if a.all:
        save_csv(pd.DataFrame(summ).drop(columns=["max_abs_diff_drift", "max_abs_diff_overlap"]), SUMMARIES / "rq1_macd.csv")
