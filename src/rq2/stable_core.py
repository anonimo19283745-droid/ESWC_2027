from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from config import K, SENSITIVITY, SUMMARIES, combinations, combo_file, save_csv
from rq1 import load
from rq1.measures import _device, batch_crowd, normalize_rows, standardized_scores

DELTAS = (0.25, 0.5, 1.0)


def dname(d: float) -> str:
    return f"{d:g}"


def compute(ds: str, m: str, batch_size: int = 512, k: int = K) -> pd.DataFrame:
    runs = load.load_runs(ds, m)
    dev = _device()
    xs = [normalize_rows(torch.as_tensor(r, dtype=torch.float32, device=dev)) for r in runs]
    n, R = xs[0].shape[0], len(xs)
    band, cnt, pos = [], [], []
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        cols = torch.arange(b0, b1, device=dev)
        zs = [standardized_scores(x[b0:b1], x, cols) for x in xs]
        band.append(batch_crowd([zs[0]], list(DELTAS), k))
        tops = [torch.sort(z, dim=1, descending=True) for z in zs]
        idx = [t.indices[:, :k] for t in tops]
        val = [t.values[:, :k] for t in tops]
        c = torch.zeros((b1 - b0, len(DELTAS), 4), device=dev)
        pk = torch.zeros((b1 - b0, k), device=dev)
        for r in range(R):
            zk = val[r][:, -1:]
            for s in range(R):
                if s == r:
                    continue
                kept = (idx[r][:, :, None] == idx[s][:, None, :]).any(-1).float()
                pk += kept
                for q, d in enumerate(DELTAS):
                    core = (val[r] > zk + d).float()
                    c[:, q, 0] += core.sum(1)
                    c[:, q, 1] += (core * kept).sum(1)
                    c[:, q, 2] += (1 - core).sum(1)
                    c[:, q, 3] += ((1 - core) * kept).sum(1)
        cnt.append(c.cpu().numpy())
        pos.append(pk.cpu().numpy())
        del zs, tops
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    band, cnt, pos = np.concatenate(band), np.concatenate(cnt), np.concatenate(pos)
    out = {"entity_id": load.train_entities(ds)}
    for q, d in enumerate(DELTAS):
        out[f"crowd_r1_d{dname(d)}"] = band[:, q]
    for q, d in enumerate(DELTAS):
        for j, nm in enumerate(("core_n", "core_kept", "margin_n", "margin_kept")):
            out[f"{nm}_d{dname(d)}"] = cnt[:, q, j].round().astype(np.int64)
    for p in range(k):
        out[f"kept_pos{p + 1}"] = pos[:, p].round().astype(np.int64)
    df = pd.DataFrame(out)
    return df


def topm_retention(df: pd.DataFrame, share: float, k: int = K) -> tuple[float, float]:
    pairs = (df["core_n_d0.5"] + df["margin_n_d0.5"]).iloc[0] / k
    ret = np.array([df[f"kept_pos{p + 1}"].sum() for p in range(k)]) / (len(df) * pairs)
    mq = share * k
    lo = int(np.floor(mq))
    if mq <= 0:
        return mq, np.nan
    num = ret[:lo].sum() + ((mq - lo) * ret[lo] if lo < k else 0.0)
    return mq, num / mq


def summarize(ds: str, m: str, df: pd.DataFrame) -> list[dict]:
    rows = []
    for d in DELTAS:
        s = dname(d)
        cn, ck, mn, mk = (df[f"{x}_d{s}"].sum() for x in ("core_n", "core_kept", "margin_n", "margin_kept"))
        has = df[f"core_n_d{s}"] > 0
        rows.append({"dataset": ds, "model": m, "delta": d,
                     "core_share": cn / (cn + mn),
                     "core_retention": ck / cn if cn else np.nan,
                     "margin_retention": mk / mn if mn else np.nan,
                     "all_retention": (ck + mk) / (cn + mn),
                     "entities_with_core": float(has.mean())})
        rows[-1]["topm_m"], rows[-1]["topm_retention"] = topm_retention(df, rows[-1]["core_share"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    summ = []
    for ds, m in combinations():
        if a.only and f"{ds}/{m}" not in a.only:
            continue
        t0 = time.time()
        df = compute(ds, m)
        save_csv(df, combo_file("stable_core", ds, m))
        pe = pd.read_csv(combo_file("rq2_rq3", ds, m), usecols=["entity_id", "overlap_mean"])
        assert (pe["entity_id"].to_numpy() == df["entity_id"].to_numpy()).all()
        tot = (df["core_kept_d0.5"] + df["margin_kept_d0.5"]) / (df["core_n_d0.5"] + df["margin_n_d0.5"])
        diff = float(np.abs(tot - pe["overlap_mean"]).max())
        rows = summarize(ds, m, df)
        assert diff < 1e-5, diff
        summ += rows
        r5 = rows[1]
        print(f"{ds}/{m}: core share {r5['core_share']:.2f}, core kept {r5['core_retention']:.3f}, "
              f"margin kept {r5['margin_retention']:.3f}, check {diff:.1e}, {time.time() - t0:.0f}s", flush=True)
    if not a.only:
        summ = pd.DataFrame(summ)
        save_csv(summ, SENSITIVITY / "delta_stable_core.csv")
        save_csv(summ[summ["delta"] == 0.5], SUMMARIES / "rq3_stable_core.csv")


if __name__ == "__main__":
    main()
