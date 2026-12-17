from __future__ import annotations

import json
from itertools import combinations as icomb

import numpy as np
import pandas as pd
import torch

from config import K, combo_file, summary_file
from rq1 import load
from rq1.measures import (TAU_MULTS, _device, batch_crowd, compute_rq1, normalize_rows,
                          standardized_scores)


def second_pass(runs, tau: float, batch_size: int = 512, k: int = K):
    dev = _device()
    xs = [normalize_rows(torch.as_tensor(r, dtype=torch.float32, device=dev)) for r in runs]
    n = xs[0].shape[0]
    hub = torch.zeros((len(xs), n), dtype=torch.int64, device=dev)
    crowd_all = []
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        cols = torch.arange(b0, b1, device=dev)
        zs = [standardized_scores(x[b0:b1], x, cols) for x in xs]
        for r, z in enumerate(zs):
            idx = torch.sort(z, dim=1, descending=True).indices[:, :k]
            hub[r] += torch.bincount(idx.reshape(-1), minlength=n)
        crowd_all.append(np.stack([batch_crowd([z], [tau], k)[:, 0] for z in zs], 1))
        del zs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return hub.T.cpu().numpy(), np.concatenate(crowd_all)


def compute(ds: str, m: str, verbose: bool = False) -> pd.DataFrame:
    runs = load.load_runs(ds, m)
    res = compute_rq1(runs, verbose=verbose)
    hub, crowd_all = second_pass(runs, res.tau)

    pairs = res.pairs
    ov = res.overlap[:, :, res.k_primes.index(K)]
    target_pairs = [pairs.index(p) for p in icomb((2, 3, 4), 2)]
    num, den = res.rescue_counts(1.0)

    ids = load.train_entities(ds)
    id2ent = {v: kk for kk, v in load.entity2id(ds).items()}
    df = pd.DataFrame({
        "entity_id": ids, "entity": [id2ent[i] for i in ids],
        "overlap_mean": ov.mean(1),
        "crowd_mean": res.crowd[:, TAU_MULTS.index(1.0)],
        "rescue_num": num, "rescue_den": den,
        "hub_mean": hub.mean(1), "hub_r1": hub[:, 0],
        "overlap_r1r2": ov[:, pairs.index((0, 1))],
        "overlap_target": ov[:, target_pairs].mean(1),
    })
    check(ds, m, df, res.tau, hub, crowd_all)
    return df


def check(ds: str, m: str, df: pd.DataFrame, tau: float, hub: np.ndarray, crowd_all: np.ndarray):
    s = json.loads(summary_file(ds, m).read_text())
    e1 = pd.read_csv(combo_file("measures", ds, m))
    assert (e1["entity_id"].to_numpy() == df["entity_id"].to_numpy()).all()
    assert abs(s["tau"] - tau) <= 1e-4 * max(1.0, abs(s["tau"]))
    assert abs(s["rescue_pooled"]["t1"] - df["rescue_num"].sum() / df["rescue_den"].sum()) <= 1e-3
    assert np.abs(df["overlap_mean"] - e1["overlap@10"]).max() <= 1e-5
    assert np.abs(df["crowd_mean"] - e1["crowd_t1"]).max() <= 1e-3
    assert (df["rescue_den"].to_numpy() == e1["n_lost"].to_numpy()).all()
    assert (hub.sum(0) == K * len(df)).all()
    rel_diff = np.abs(crowd_all.mean(1) - df["crowd_mean"]) / np.maximum(1.0, df["crowd_mean"])
    assert rel_diff.max() <= 1e-5
