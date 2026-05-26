# AttackPathGNN

Reference implementation, training pipeline and evaluation artefacts for
**AttackPathGNN**, a heterogeneous-graph neural network for smart-contract
vulnerability detection. The model grounds classification in an explicit
cross-function attack path rather than in pattern-level co-occurrence, and
produces a per-verdict structural attribution (affected functions, the
broken precondition chain, and the shared state variables that justify it).

This repository contains everything needed to reproduce the numbers reported
in the manuscript on the SmartBugs Curated benchmark.

---

## Headline numbers

Evaluated on the 143-contract vulnerable subset of SmartBugs Curated across
five seeds {1, 2, 3, 4, 5}:

| Metric | Value |
|---|---|
| Mean detection rate (strict) | **90.8 ± 2.5 %** |
| Macro-averaged per-category rate | **95.7 ± 0.7 %** |
| Best seed | 94.4 % (135 / 143) |
| Worst seed | 88.1 % (126 / 143) |
| Slither v0.11.5 (re-run by us) | 45.5 % |
| Mythril v0.24.8 (re-run by us, Docker) | 57.3 % |
| Rule-only ablation (same preconditions, no GNN) | 16.8 % |

All baselines were re-executed by us on the same 143-contract release with
per-pragma Solidity compiler switching. Per-category results, the rule-only
ablation, calibration and failure analysis are reproduced from the JSON
artefacts in `results/`.

---

## Repository layout

```
GNN/
├── src/                        Python source (flat layout, all scripts importable)
│   ├── attackpathgnn.py        Core model + graph builder + precondition extractor
│   ├── unified_data_loader.py  Shared dataset loader used by every eval script
│   ├── train_multi_seed.py     Multi-seed training driver
│   ├── eval_smartbugs_curated.py
│   ├── eval_smartbugs_wild.py
│   ├── eval_per_vuln_type.py
│   ├── eval_static_baselines.py    Slither + Mythril re-runs on Curated
│   ├── slither_baseline.py     Slither-only baseline (legacy run)
│   ├── slither_map.py          Slither finding -> DASP10 category mapping
│   ├── aggregate_multiseed.py  Aggregate mu ± sigma across seeds
│   ├── run_benchmark.py        End-to-end benchmarking driver
│   └── viz_best_new_martie.py  Figure generation
│
├── analysis/                   Post-processing helpers
│   ├── _summarize_results.py
│   └── _analyze_misses.py
│
├── data/
│   └── smartbugs-curated/      143-contract benchmark (158 files, ~630 KB)
│
├── checkpoints/                Trained models (5 seeds, ~35.5 MB)
│   ├── seed_{1..5}_best.pt
│   ├── seed_{1..5}_train.json
│   └── training_summary.json
│
└── results/                    Evaluation artefacts (paper numbers come from here)
    ├── curated/                Per-seed evaluations on SmartBugs Curated
    │   ├── curated_seed_{1..5}.json
    │   └── curated_summary.json     (mu ± sigma over 5 seeds)
    ├── baselines/              Slither + Mythril on Curated
    │   ├── static_baselines_results.json
    │   ├── static_baselines_run.log
    │   └── slither_baseline_results.json
    ├── per_category/           DASP10-level breakdowns
    │   ├── per_vuln_type_results.json
    │   └── smartbugs_curated_results.json
    ├── ablation/               Rule-only and component ablations
    │   └── ablation_results.json
    ├── full_eval/              Comprehensive evaluation
    │   └── results_v2.json
    └── figures/                Pre-generated figures
        ├── fig1_accuracy_comparison.png
        ├── fig2_interference_graph.png
        ├── fig3_precondition_heatmap.png
        ├── fig4_ablation_study.png
        └── case_study_output.png
```

---

## Setup

### Python environment

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
# or:  source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### Solidity toolchain (required for parsing and for baselines)

```bash
pip install slither-analyzer solc-select
solc-select install 0.4.24 0.4.25 0.5.0 0.5.16 0.6.0 0.6.12 0.7.0 0.7.6 0.8.0 0.8.19
solc-select use 0.8.19
```

The per-pragma compiler list above covers the versions exercised by the
Curated benchmark. `eval_static_baselines.py` and `eval_smartbugs_curated.py`
switch compilers automatically from each contract's `pragma` directive.

### Mythril (optional, only for the Mythril baseline)

Mythril is invoked via the official Docker image so it ships its own
Solidity Version Manager (`svm`) inside the container; only Docker Desktop
is required on the host:

```bash
docker pull mythril/myth:latest
```

The script provisions a named Docker volume (`svm_cache`) so `svm install`
runs only once per Solidity version across the whole benchmark.

---

## Reproducing the headline numbers

From the repository root:

```bash
cd src

# 1) Per-seed evaluation on Curated (uses the 5 .pt checkpoints in ../checkpoints/)
python eval_smartbugs_curated.py \
    --data ../data/smartbugs-curated \
    --ckpt-dir ../checkpoints \
    --out ../results/curated

# 2) Aggregate mu ± sigma across seeds
python aggregate_multiseed.py \
    --in ../results/curated \
    --out ../results/curated/curated_summary.json

# 3) Per-category DASP10 breakdown
python eval_per_vuln_type.py \
    --data ../data/smartbugs-curated \
    --ckpt-dir ../checkpoints \
    --out ../results/per_category/per_vuln_type_results.json

# 4) Rule-only ablation (deterministic; no checkpoint needed)
python eval_smartbugs_curated.py \
    --data ../data/smartbugs-curated \
    --rule-only \
    --out ../results/ablation/ablation_results.json
```

The expected `curated_summary.json` reports `mean=0.908, std=0.025` over five
seeds.

## Reproducing the baselines (Table 7)

```bash
cd src
python eval_static_baselines.py \
    --data ../data/smartbugs-curated \
    --out ../results/baselines/static_baselines_results.json \
    --slither --mythril
```

Runtime on a single workstation: approximately 2.5 hours (Mythril dominates).
Output is written incrementally so the run can be interrupted and resumed.

## Re-training (optional)

```bash
cd src
python train_multi_seed.py \
    --seeds 1 2 3 4 5 \
    --out-dir ../checkpoints
```

Per-seed training takes ~30 minutes on a consumer GPU (NVIDIA RTX 4060 / 8 GB).

---

## Citing

If you use this code or the published numbers, please cite the AttackPathGNN
manuscript (see paper for the canonical BibTeX entry).

## License

See `data/smartbugs-curated/LICENSE` for the benchmark license. The source
code is released under the MIT License unless noted otherwise per file.
