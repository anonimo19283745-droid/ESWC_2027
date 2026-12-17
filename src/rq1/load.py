from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from argparse import Namespace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from config import DATA_DIR, LP_DIR, MODELS_DIR, SEEDS, combinations

RDF2VEC_PREFIX = "http://example.org/"


def _import_linkperdition():
    if str(LP_DIR) not in sys.path:
        sys.path.insert(0, str(LP_DIR))
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    import training_utils
    import kge.data
    return training_utils, kge.data


def _read_tsv(path: Path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\r\n").split("\t") for line in f if line.strip()]


@lru_cache(maxsize=None)
def entity2id(dataset: str) -> dict:
    return {e: int(i) for e, i in _read_tsv(DATA_DIR / dataset / "ent2id.txt")}


@lru_cache(maxsize=None)
def relation2id(dataset: str) -> dict:
    return {r: int(i) for r, i in _read_tsv(DATA_DIR / dataset / "rel2id.txt")}


@lru_cache(maxsize=None)
def train_triples(dataset: str):
    return _read_tsv(DATA_DIR / dataset / "train.txt")


@lru_cache(maxsize=None)
def train_entities(dataset: str) -> np.ndarray:
    e2id = entity2id(dataset)
    ents = {e2id[h] for h, _, t in train_triples(dataset)} | {e2id[t] for h, _, t in train_triples(dataset)}
    return np.array(sorted(ents), dtype=np.int64)


def run_dirs(dataset: str, model: str) -> list[Path]:
    base = MODELS_DIR / dataset / f"{dataset} {model}"
    out = []
    for s in SEEDS:
        name = (f"{dataset}_{model}_best_seed_init_42_500_reprod_True" if s == 42
                else f"{dataset}_{model}_best_all_{s}_500_reprod_True")
        d = base / name
        cfg = json.loads((d / "config.json").read_text())
        for key in ("seed_init", "seed_neg", "seed_order", "seed_forward"):
            assert cfg[key] == s, f"{d}: {key}={cfg[key]} != {s}"
        assert cfg["model"] == model, f"{d}: model {cfg['model']}"
        out.append(d)
    return out


def load_kge_model(run_dir: Path, dataset: str, device: str = "cpu") -> torch.nn.Module:
    training_utils, _ = _import_linkperdition()
    cfg = json.loads((run_dir / "config.json").read_text())
    cfg["data_dir"] = str(DATA_DIR / dataset)
    args = Namespace(**cfg)
    e2id = dict(entity2id(dataset))
    r2id = dict(relation2id(dataset))
    if args.use_inverse:
        n = len(r2id)
        for rel, idx in list(r2id.items()):
            r2id[rel + "_inv"] = idx + n
    with contextlib.redirect_stdout(io.StringIO()):
        model = training_utils.init_model(args, e2id, r2id, args.init_function,
                                          args.seed_forward, args.seed_init)
    state = torch.load(run_dir / "model.pth", map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    return model


def _kge_embeddings(run_dir: Path, dataset: str, model: str) -> np.ndarray:
    if model == "RGCN":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        m = load_kge_model(run_dir, dataset, device)
        with torch.no_grad():
            emb = m.encode().float().cpu().numpy()
    else:
        state = torch.load(run_dir / "model.pth", map_location="cpu")
        emb = state["entity_emb.weight"].float().numpy()
    assert emb.shape[0] == len(entity2id(dataset)), emb.shape
    return emb[train_entities(dataset)]


def _rdf2vec_embeddings(dataset: str, seed: int) -> np.ndarray:
    path = MODELS_DIR / dataset / f"{dataset} RDF2Vec" / f"{dataset}_embeddings_rs{seed}.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    e2id = entity2id(dataset)
    vecs = {}
    for uri, v in raw.items():
        assert uri.startswith(RDF2VEC_PREFIX), uri
        vecs[e2id[uri[len(RDF2VEC_PREFIX):]]] = v
    ids = train_entities(dataset)
    missing = [i for i in ids if i not in vecs]
    assert not missing, f"RDF2Vec {dataset} rs{seed}: {len(missing)} training entities missing"
    extra = set(vecs) - set(ids.tolist())
    if extra:
        print(f"[load] RDF2Vec {dataset} rs{seed}: ignoring {len(extra)} non-training entities")
    return np.asarray([vecs[i] for i in ids], dtype=np.float32)


def load_runs(dataset: str, model: str) -> list[np.ndarray]:
    if model == "RDF2Vec":
        return [_rdf2vec_embeddings(dataset, s) for s in SEEDS]
    return [_kge_embeddings(d, dataset, model) for d in run_dirs(dataset, model)]


if __name__ == "__main__":
    for ds, m in combinations():
        runs = load_runs(ds, m)
        print(ds, m, [r.shape for r in runs][0], "finite:", all(np.isfinite(r).all() for r in runs))
