# Understanding the Effects of Knowledge Graph Embedding Instability on Entity Similarity: supplemental material

Code, per-entity results and summaries behind the measures, figures and tables of the paper: eight knowledge graph embedding (KGE) models, three benchmarks, five seeds per model and dataset.

## Contents

1. [Repository structure](#1-repository-structure)
2. [From the paper to the repository](#2-from-the-paper-to-the-repository)
3. [Datasets](#3-datasets)
4. [Execution details](#4-execution-details)

## 1. Repository structure

```
├── README.md
├── src/
│   ├── config.py
│   ├── plotting.py, tables.py    shared style and output of figures and tables
│   ├── rq1/                      Overlap@k, Drift, Consensus Drift, tau, Rescue, Crowd@k, CKA, MACD, RQ1 regression
│   └── rq2/                      entity descriptors, RQ2 regressions, classes, agreement between models, RQ3 analyses
├── scripts/                      one script per figure and table, named after the paper
├── results/
│   ├── per_entity/               one CSV per model and dataset, one row per entity
│   ├── per_pair/                 one CSV per model and dataset, one row per pair of runs
│   ├── summaries/                values per model and dataset
│   └── sensitivity/              other values of theta and delta
├── figures/                      output of the figure scripts (PDF and PNG)
└── tables/                       output of the table scripts (LaTeX)
```

| File in `src/` | Content |
|---|---|
| `rq1/load.py` | loads the entity embeddings of the five runs, restricted to the entities of the training graph |
| `rq1/measures.py` | all RQ1 measures except MACD, for all pairs of runs |
| `rq1/macd.py` | MACD on the different neighbor sets, and for core and margin neighbors |
| `rq1/regression.py` | rank regression with bootstrap confidence intervals |
| `rq1/run_all.py` | computes and saves the RQ1 results |
| `rq1/verify_loader.py` | recomputes the test MRR of a loaded model and compares it with the one stored at training time |
| `rq2/descriptors.py`, `rq2/build_descriptors.py` | entity descriptors |
| `rq2/descriptor_stats.py` | statistics of Table 1 |
| `rq2/per_entity.py`, `rq2/run.py` | per-entity inputs of RQ2 and RQ3 |
| `rq2/stable_core.py` | band size on one run, stable core, margin and top-m retention, for three values of delta |
| `rq2/analysis.py` | regressions, classes, agreement between models, AUROC |

Datasets, trained models and embeddings are not included. Section 3 tells where to obtain the datasets.

## 2. From the paper to the repository

| Paper | Results | Script |
|---|---|---|
| Table 1 | `results/summaries/descriptor_distributions.csv`, `results/summaries/descriptor_shares.csv`, `results/summaries/relation_stats.csv` | `scripts/tab1_datasets.py` |
| Figure 2 | `results/per_entity/measures/`, `results/summaries/rq1/` | `scripts/fig2_rq1_main.py` |
| Figure 3 | `results/summaries/rq1/` | `scripts/fig3_rq1_regression.py` |
| Figure 4 | `results/summaries/rq2_coefficients.csv` | `scripts/fig4_rq2_coef_summary.py` |
| Table 2 | `results/summaries/rq3_auroc.csv`, `results/summaries/rq3_stable_core.csv` | `scripts/tab2_rq3.py` |
| Figure A.1 | `results/summaries/lost_rank_counts/` | `scripts/figA1_lost_rank_ecdf.py` |
| Figure A.2 | `results/summaries/rq1/` | `scripts/figA2_overlap_curve.py` |
| Figure A.3 | `results/summaries/rq2_degree_classes.csv` | `scripts/figA3_rq2_degree_rescue.py` |
| Table A.1 | `results/summaries/rq1_summary.csv` | `scripts/tabA1_rq1_correlations.py` |
| Table A.2 | `results/summaries/rq3_auroc.csv` (column `auroc`), `results/summaries/rq3_stable_core.csv` (column `core_retention`) | `src/rq2/analysis.py`, `src/rq2/stable_core.py` |
| Table A.1, caption: coefficients, confidence intervals and R² of the RQ1 regression | `results/summaries/rq1_summary.csv` | `src/rq1/run_all.py` |
| Section 3.2: sensitivity of the pooled Rescue to tau | `results/summaries/rq1_summary.csv` | `scripts/fig2_rq1_main.py` |
| Section 3.4: delta of 0.25 and 1, unstable entities | `results/sensitivity/delta_auroc.csv` | `src/rq2/analysis.py` |
| Section 3.4: delta of 0.25 and 1, stable neighbors | `results/sensitivity/delta_stable_core.csv` | `src/rq2/stable_core.py` |
| Section 4: test MRR of the link prediction models | `results/summaries/mrr.csv` | trained with the code of https://github.com/Wimmics/LinkPerdition |
| Section 5.1: MACD distributions and correlations with Drift | `results/per_entity/macd/`, `results/summaries/rq1_macd.csv`, `figures/extra_rq1_macd.pdf` | `scripts/extra_rq1_macd.py` |
| Section 5.2: coefficients, confidence intervals and R² of the three RQ2 regressions | `results/summaries/rq2_coefficients.csv`, `results/summaries/rq2_r2.csv` | `src/rq2/analysis.py` |
| Section 5.2: pooled Rescue per Twins class | `results/summaries/rq2_twins_classes.csv` | `src/rq2/analysis.py` |
| Section 5.2: theta of 0.3 and 0.7 | `results/sensitivity/theta_coefficients.csv` | `src/rq2/analysis.py` |
| Section 5.2: agreement between models, and of each model with itself | `results/summaries/rq2_cross_model.csv`, `results/summaries/rq3_auroc.csv` (column `rho` of the rows `two_runs`) | `src/rq2/analysis.py` |
| Section 5.3: AUROC, core, margin and top-m per combination | `results/summaries/rq3_auroc.csv`, `results/summaries/rq3_stable_core.csv` | `src/rq2/analysis.py`, `src/rq2/stable_core.py` |
| Counts and medians quoted in Section 5 | all of the above | `scripts/text_numbers.py` |

Figure 1 is an illustration with toy examples and involves no data.

## 3. Datasets

The datasets are only needed to recompute the results from the training graph or from the embeddings.

| Dataset | Source |
|---|---|
| FB15k-237 | OpenKE split: https://github.com/thunlp/OpenKE/tree/OpenKE-PyTorch/benchmarks/FB15K237 |
| WN18RR | https://github.com/Wimmics/LinkPerdition/tree/main/data/WN18RR |
| CoDEx-S | https://github.com/Wimmics/LinkPerdition/tree/main/data/codex-s |

## 4. Execution details

- Seeds of the runs: 42, 283, 358, 698, 887. Bootstrap: 1,000 resamples over entities, generator seeded with 0.
- All training runs were performed on the same virtual machine (40 GB of a virtualized NVIDIA H100 GPU, profile H100-40C, 16 vCPUs, 64 GB RAM, CUDA 13.0).
