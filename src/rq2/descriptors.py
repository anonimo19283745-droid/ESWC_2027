from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rq2.common import THETAS

MANY_THRESHOLD = 1.5


def degree_stats(triples, ents):
    idx = {e: i for i, e in enumerate(ents)}
    n = len(ents)
    deg, din, dout = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    rels = [set() for _ in range(n)]
    for h, r, t in triples:
        ih, it = idx[h], idx[t]
        dout[ih] += 1
        din[it] += 1
        deg[ih] += 1
        if it != ih:
            deg[it] += 1
        rels[ih].add(r)
        rels[it].add(r)
    return deg, din, dout, np.array([len(s) for s in rels])


def clustering(triples, ents):
    g = nx.Graph()
    g.add_nodes_from(ents)
    g.add_edges_from((h, t) for h, _, t in triples if h != t)
    c = nx.clustering(g)
    return np.array([c[e] for e in ents], dtype=float)


def pagerank(triples, ents):
    w = defaultdict(int)
    for h, _, t in triples:
        w[(h, t)] += 1
    g = nx.DiGraph()
    g.add_nodes_from(ents)
    g.add_weighted_edges_from((h, t, c) for (h, t), c in w.items())
    pr = nx.pagerank(g, alpha=0.85, weight="weight")
    return np.array([pr[e] for e in ents], dtype=float)


def context_matrix(triples, ents):
    idx = {e: i for i, e in enumerate(ents)}
    ctx = {}
    rows, cols = [], []
    for h, r, t in triples:
        for e, c in ((h, (r, t, "out")), (t, (r, h, "in"))):
            j = ctx.setdefault(c, len(ctx))
            rows.append(idx[e])
            cols.append(j)
    m = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(ents), len(ctx)))
    m.data[:] = 1
    m.sum_duplicates()
    m.data[:] = 1
    return m


def twins(triples, ents, thetas=THETAS, block: int = 1024):
    m = context_matrix(triples, ents)
    size = np.asarray(m.sum(1)).ravel().astype(np.float64)
    mt = m.T.tocsc()
    n = len(ents)
    out = {th: np.zeros(n, int) for th in thetas}
    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)
        inter = (m[b0:b1] @ mt).tocoo()
        i, j, v = inter.row + b0, inter.col, inter.data.astype(np.float64)
        keep = i != j
        i, j, v = i[keep], j[keep], v[keep]
        jac = v / (size[i] + size[j] - v)
        for th in thetas:
            out[th] += np.bincount(i[jac >= th - 1e-12], minlength=n)
    return out, m


def many_share(triples, ents, threshold: float = MANY_THRESHOLD):
    n_trip = defaultdict(int)
    tails, heads = defaultdict(set), defaultdict(set)
    for h, r, t in triples:
        n_trip[r] += 1
        tails[r].add(t)
        heads[r].add(h)
    hpt = {r: n_trip[r] / len(tails[r]) for r in n_trip}
    tph = {r: n_trip[r] / len(heads[r]) for r in n_trip}
    idx = {e: i for i, e in enumerate(ents)}
    on_many = np.zeros(len(ents), int)
    deg = np.zeros(len(ents), int)
    for h, r, t in triples:
        head_many, tail_many = hpt[r] >= threshold, tph[r] >= threshold
        if h == t:
            deg[idx[h]] += 1
            on_many[idx[h]] += int(head_many or tail_many)
        else:
            deg[idx[h]] += 1
            deg[idx[t]] += 1
            on_many[idx[h]] += int(head_many)
            on_many[idx[t]] += int(tail_many)
    return on_many / deg, hpt, tph


def compute_descriptors(triples, ents, thetas=THETAS) -> pd.DataFrame:
    deg, din, dout, rdiv = degree_stats(triples, ents)
    tw, _ = twins(triples, ents, thetas)
    many, _, _ = many_share(triples, ents)
    df = pd.DataFrame({"entity": ents, "deg": deg, "deg_in": din, "deg_out": dout, "rel_div": rdiv,
                       "clust": clustering(triples, ents), "pagerank": pagerank(triples, ents)})
    for th in thetas:
        df[f"twins_{th:g}"] = tw[th]
    df["many"] = many
    return df
