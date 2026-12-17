from __future__ import annotations

import argparse
import time

from config import DATASETS, combinations, combo_file, save_csv
from rq2.build_descriptors import build as build_descriptors
from rq2.per_entity import compute


def run_per_entity(ds: str, m: str, force: bool = False):
    out = combo_file("rq2_rq3", ds, m)
    if out.exists() and not force:
        print(f"[skip] per-entity {ds} {m}")
        return
    t0 = time.time()
    save_csv(compute(ds, m), out)
    print(f"[done] per-entity {ds} {m} ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--descriptors", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.all or a.descriptors:
        for ds in DATASETS:
            build_descriptors(ds, a.force)
        if a.all:
            for ds, m in combinations():
                run_per_entity(ds, m, a.force)
    else:
        assert a.dataset and a.model
        build_descriptors(a.dataset, a.force)
        run_per_entity(a.dataset, a.model, a.force)


if __name__ == "__main__":
    main()
