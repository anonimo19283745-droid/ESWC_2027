from __future__ import annotations

import time

import pandas as pd

from config import descriptors_file, save_csv
from rq1 import load
from rq2.common import THETAS
from rq2.descriptors import compute_descriptors


def build(ds: str, force: bool = False) -> pd.DataFrame:
    out = descriptors_file(ds)
    if out.exists() and not force:
        print(f"[skip] descriptors {ds}")
        return pd.read_csv(out)
    t0 = time.time()
    ids = load.train_entities(ds)
    id2ent = {v: k for k, v in load.entity2id(ds).items()}
    ents = [id2ent[i] for i in ids]
    triples = [tuple(t) for t in load.train_triples(ds)]
    df = compute_descriptors(triples, ents, THETAS)
    df.insert(0, "entity_id", ids)
    save_csv(df, out)
    print(f"[done] descriptors {ds}: {len(df)} entities, {time.time() - t0:.0f}s", flush=True)
    return df
