from __future__ import annotations

from config import ALL_MODELS, DATASETS

THETAS = (0.3, 0.5, 0.7)
N_BOOT = 1000
SEED = 0

MODELS = list(ALL_MODELS)
DATASETS = list(DATASETS)
DESCRIPTORS = ["deg", "rel_div", "clust", "twins_0.5", "many"]
OUTCOMES = ["overlap_mean", "crowd_mean", "drift_cons"]
MIN_CLASS_SIZE = 10

DEG_CLASSES = [("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20),
               ("21-50", 21, 50), (">50", 51, None)]
TWINS_CLASSES = [("0", 0, 0), ("1-2", 1, 2), ("3-10", 3, 10), ("11-50", 11, 50), (">50", 51, None)]
