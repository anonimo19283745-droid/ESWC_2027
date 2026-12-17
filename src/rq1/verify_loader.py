import argparse
import contextlib
import io
import json

import numpy as np
import torch

from config import KGE_MODELS
from rq1 import load


def recompute_mrr(dataset: str, model_name: str, seed_idx: int = 1):
    _, kdata = load._import_linkperdition()
    from kge.eval import evaluate
    run_dir = load.run_dirs(dataset, model_name)[seed_idx]
    cfg = json.loads((run_dir / "config.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load.load_kge_model(run_dir, dataset, dev)
    e2id, r2id = load.entity2id(dataset), load.relation2id(dataset)
    split = lambda s: kdata.convert_to_id_arrays(kdata.load_triples(str(load.DATA_DIR / dataset / f"{s}.txt")),
                                                 e2id, r2id, use_inverse=cfg["use_inverse"], split=s)
    test, train, valid = split("test"), split("train"), split("valid")
    all_tr = tuple(np.concatenate([a[i] for a in (train, valid, test)]) for i in range(3))
    with contextlib.redirect_stderr(io.StringIO()), torch.no_grad():
        metrics = evaluate(model, test, all_tr, use_inverse=cfg["use_inverse"])
    stored = json.loads((run_dir / "metrics.json").read_text())
    return metrics["pessimistic"]["MRR"], stored["pessimistic"]["MRR"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="codex-s")
    a = ap.parse_args()
    for m in KGE_MODELS:
        try:
            got, ref = recompute_mrr(a.dataset, m)
            print(f"{a.dataset:10s} {m:12s} recomputed MRR={got:.4f} stored={ref:.4f} "
                  f"{'OK' if abs(got - ref) < 2e-3 else 'MISMATCH'}", flush=True)
        except FileNotFoundError as e:
            print(f"{a.dataset:10s} {m:12s} skipped ({e})")
