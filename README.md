# Protein structure quality assessment across 40 machine learning models

**Can a model trained on 3Drobot estimate the quality of CASP16 predictions?** This benchmark scores existing candidate structures using features derived from the candidate alone. Reference structures supply the training and evaluation labels. The task is quality estimation, separate from generating a fold from sequence.

[Read the seven-page report](Benchmark.pdf) · [Model summaries](results/comparison/benchmark/complete/summary.csv) · [Seed-level results](results/comparison/benchmark/complete/seed_metrics.csv) · [Run protocol](results/comparison/benchmark/complete/protocol.json)

## Main finding

The model with the lowest Cα-lDDT prediction error changed between test sets. These results average five seeds with 42,000 training candidates per fit.

| Test set | Leading implementation | RMSE ↓ | Relative L2 ↓ | R² ↑ |
| --- | --- | ---: | ---: | ---: |
| 3Drobot | M10 · NODE | 0.1262 | 20.79% | 0.4848 |
| CASP16 | M17 · FT-Transformer | 0.1697 | 20.04% | −0.0835 |

The negative external R² means that even the full-training leader had higher average squared error than a constant equal to the external label mean. That mean is a retrospective reference. A useful next test is a baseline fitted exclusively on training labels.

Across all six sizes, NODE at 5,000 examples recorded the lowest external mean RMSE (0.1658). This exploratory result cannot serve as an independent test of a size chosen using CASP16.

## Study design

| Dataset | Role | Candidates | Protein groups in test |
| --- | --- | ---: | ---: |
| 3Drobot | Training | 42,000 | — |
| 3Drobot | Validation | 9,000 | — |
| 3Drobot | Internal test | 9,000 | 30 |
| CASP16 | External test | 6,740 | 19 |

The [split code](src/benchmark_data.py) groups exact reference sequences, gives CASP16 precedence and shuffles eligible 3Drobot groups with seed 42. The 70/15/15 allocation applies to reference groups. Related proteins can still occur across partitions. CASP16 results cover the eligible subset only.

- **40 implementations** across linear, kernel, tree, tabular neural, convolution, attention, graph and geometric families. See the [model registry](models/__init__.py).
- **Six nested sizes** of 1,000, 5,000, 10,000, 20,000, 30,000 and 42,000 candidates for seeds 42, 123, 456, 789 and 2026.
- **1,200 fits** × two test panels × five targets = **12,000 evaluation rows**. A row records multiple metrics for one output.
- **Five labels** from [Cα coordinates](src/structure.py) include lDDT, RMSD in Å, fixed-correspondence TM and GDT-TS variants, and contact recall. The scores use this project's definitions and do not constitute official CASP results.

[Metrics](src/benchmark_metrics.py) include pooled error and correlation plus within-protein selection regret and top-five success. Pooled errors weight candidates equally, so proteins with more predictions contribute more. For the same target vector, RMSE and relative L2 give equivalent rankings. Compare models within a target and panel.

## Inspect results without training

From the repository root, run the following with Python 3 to print the five lowest external full-training lDDT errors.

```bash
python3 - <<'PY'
import csv
with open("results/comparison/benchmark/complete/summary.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f) if
            (r["panel"], r["target"], r["size"]) == ("external", "lddt_ca", "full")]
assert len(rows) == 40
for r in sorted(rows, key=lambda r: float(r["rmse_mean"]))[:5]:
    print(r["model"], r["name"], round(float(r["rmse_mean"]), 5))
PY
```

To regenerate the tables from existing per-fit JSON records, run `python3 compare_models.py`. This rewrites the comparison outputs without training. [Resource measurements](results/comparison/benchmark/complete/resources.csv) repeat training time across panels, so count each fit once.

## Reproduce the experiment

The following Bash commands assume Linux or WSL and a compatible Python environment. Package versions are unpinned. For Intel GPU acceleration install an XPU-enabled PyTorch build compatible with your driver. Use CPU if needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy scipy scikit-learn threadpoolctl gemmi biopython torch
python3 run_model.py --list
```

Obtain 3Drobot native structures and decoys and the CASP16 targets and predictions under their respective usage terms. Preserve the source folder structure under `data/interim/3drobot/`, `data/interim/casp16/targets/` and `data/interim/casp16/predictions/`. Alternatively provide `data/manifests/pairs.csv` with columns `source,target,reference,candidate` and structure paths relative to `data/`.

```bash
python3 run_model.py --scan
python3 run_model.py --prepare-only
python3 run_model.py M17 --device auto --sizes 1000 --seeds 42 --tag smoke
```

Check `data/processed/issues.csv` and the split counts before a full run. Use a separate tag to preserve the recorded benchmark.

```bash
for model in M{01..40}; do
    python3 run_model.py "$model" --device auto --tag replication || break
done
python3 compare_models.py --tag replication
```

[Training](src/train.py) writes per-fit JSON under `results/` and prediction arrays under `predictions/`. A completed fit removes its temporary checkpoint. NPZ files contain row IDs, target names, labels and predictions. They support rescoring those candidates. Inference on new structures requires a retained fitted estimator and preprocessing state or retraining.

## Scope and attribution

The benchmark compares these implementations under a common data protocol. Differences in representation, compute budget and training procedure limit architecture-level conclusions. The 19 external groups are a small basis for generalization claims. A useful extension would evaluate per-protein errors on an independent collection with a frozen protocol.

**Author** — Harshith Tata. For reuse, cite the repository revision and acknowledge the original 3Drobot and CASP16 data providers. Dataset permissions remain with their respective providers.
