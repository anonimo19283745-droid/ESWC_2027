from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("KGE_DATA_DIR", ROOT / "datasets"))
MODELS_DIR = Path(os.environ.get("KGE_MODELS_DIR", ROOT / "models"))
LP_DIR = Path(os.environ.get("LINKPERDITION_DIR", ROOT / "third_party" / "LinkPerdition"))
RESULTS = Path(os.environ.get("KGE_RESULTS_DIR", ROOT / "results"))
FIGURES = Path(os.environ.get("KGE_FIGURES_DIR", ROOT / "figures"))
TABLES = Path(os.environ.get("KGE_TABLES_DIR", ROOT / "tables"))

PER_ENTITY = RESULTS / "per_entity"
PER_PAIR = RESULTS / "per_pair"
SUMMARIES = RESULTS / "summaries"
SENSITIVITY = RESULTS / "sensitivity"

K = 10
SEEDS = (42, 283, 358, 698, 887)
KGE_MODELS = ("TransE", "RotatE", "DistMult", "ComplEx", "ConvE", "RGCN", "Transformer")
ALL_MODELS = KGE_MODELS + ("RDF2Vec",)
DATASETS = ("WN18RR", "FB15k-237", "codex-s")
DATASET_LABEL = {"WN18RR": "WN18RR", "FB15k-237": "FB15k-237", "codex-s": "CoDEx-S"}


def combinations():
    return [(ds, m) for ds in ("codex-s", "FB15k-237", "WN18RR") for m in ALL_MODELS
            if not (ds == "FB15k-237" and m == "RGCN")]


def combo_file(kind: str, dataset: str, model: str) -> Path:
    return PER_ENTITY / kind / f"{dataset}_{model}.csv"


def descriptors_file(dataset: str) -> Path:
    return PER_ENTITY / "descriptors" / f"{dataset}.csv"


def pairs_file(dataset: str, model: str) -> Path:
    return PER_PAIR / f"{dataset}_{model}.csv"


def summary_file(dataset: str, model: str) -> Path:
    return SUMMARIES / "rq1" / f"{dataset}_{model}.json"


def lost_ranks_file(dataset: str, model: str) -> Path:
    return SUMMARIES / "lost_rank_counts" / f"{dataset}_{model}.csv"


def save_csv(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
