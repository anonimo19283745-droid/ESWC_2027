from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from config import DATASETS, SUMMARIES, descriptors_file, save_csv
from rq1 import load
from rq2.descriptors import MANY_THRESHOLD, many_share

LABELS = {"deg": "Degree", "rel_div": "Relational diversity", "clust": "Local density",
          "twins_0.5": "Twins (θ = 0.5)", "many": "Many"}


def cardinality(hpt: float, tph: float) -> str:
    h, t = hpt >= MANY_THRESHOLD, tph >= MANY_THRESHOLD
    return {(False, False): "1-1", (False, True): "1-N", (True, False): "N-1", (True, True): "N-N"}[(h, t)]


def main():
    dist, shares, rels = [], [], []
    for ds in DATASETS:
        df = pd.read_csv(descriptors_file(ds), dtype={"entity": str})
        ids = load.train_entities(ds)
        assert len(df) == len(ids) and (df["entity_id"].to_numpy() == ids).all()
        triples = [tuple(t) for t in load.train_triples(ds)]
        n_ent, n_tri = len(df), len(triples)
        for c, name in LABELS.items():
            v = df[c].to_numpy(float)
            q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            dist.append({"dataset": ds, "descriptor": c, "label": name, "n": n_ent, "median": med, "q1": q1,
                         "q3": q3, "mean": v.mean(), "min": v.min(), "max": v.max(),
                         "share_zero": float((v == 0).mean())})
        d, tw, mn, cl = df["deg"], df["twins_0.5"], df["many"], df["clust"]
        shares.append({"dataset": ds, "n_entities": n_ent, "n_triples": n_tri, "mean_degree_2T_over_E": 2 * n_tri / n_ent,
                       "deg_eq_1": (d == 1).mean(), "deg_le_2": (d <= 2).mean(), "deg_le_5": (d <= 5).mean(),
                       "twins_ge_1": (tw >= 1).mean(), "twins_gt_10": (tw > 10).mean(),
                       "many_gt_0.5": (mn > 0.5).mean(), "many_eq_1": (mn == 1).mean(),
                       "local_density_eq_0": (cl == 0).mean()})
        cnt = Counter(r for _, r, _ in triples)
        ents = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
        _, hpt, tph = many_share(triples, ents)
        for r, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            rels.append({"dataset": ds, "relation": r, "n_triples": c, "share": c / n_tri,
                         "heads_per_tail": hpt[r], "tails_per_head": tph[r],
                         "cardinality": cardinality(hpt[r], tph[r])})
    save_csv(pd.DataFrame(dist), SUMMARIES / "descriptor_distributions.csv")
    save_csv(pd.DataFrame(shares), SUMMARIES / "descriptor_shares.csv")
    save_csv(pd.DataFrame(rels), SUMMARIES / "relation_stats.csv")


if __name__ == "__main__":
    main()
