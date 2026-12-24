# Protein structure quality benchmark

Each model estimates the quality of an existing candidate structure. None generates coordinates from a sequence. The task requires pairs of candidate and experimental reference structures. Only candidates supply model inputs.

## Start in WSL

Run commands at the repository root with your virtual environment active. The existing environment can be reused.

```bash
source .venv/bin/activate
python3 -m pip install -r requirements-xpu.txt
python3 run_model.py --scan
python3 -m tests.smoke --device xpu
```

For CPU-only installations install a CPU build of PyTorch and the packages in `requirements-core.txt`. Run `python3 -m tests.smoke --device cpu`. The smoke test uses a temporary synthetic dataset. `python3 -m unittest discover -v` tests split isolation, transformations, recovery, ranking and result validation.

If you have only initialized Git and made placeholders, run `git fetch origin main` and inspect `git show origin/main:scripts/first_pull.py`. The command `git show origin/main:scripts/first_pull.py | python3 -` backs up overlapping untracked files in a sibling directory before a fast-forward checkout. It stops on divergent history or overlapping staged files. Future updates use `git pull --ff-only origin main`.

## Check the data

All 40 models use exactly two datasets. 3DRobot supplies the training, validation and internal test partitions. Every eligible CASP16 candidate goes to external testing only. No CASP16 examples contribute to normalization, fitting, early stopping or checkpoint selection.

After switching to this protocol, run `python3 run_model.py --prepare-only --refresh` once to inspect the new counts. Old cache versions also rebuild automatically. If you already generated results with another protocol, use a fresh tag such as `--tag robot` on both the runner and comparison commands to keep them separate.

Extract the outer archives first. During discovery, the loader expands nested 3DRobot .tar.bz2 files into sibling folders, preserving the archives and skipping nonempty destination folders on repeat scans. Keep enough space for the extracted structures. Run `--scan` before a long run and check the counts, example pairs and exclusions. A successful scan verifies the references and at least one candidate per source. It does not validate every candidate. The first model builds the full cache automatically. For a separate preparation step use `python3 run_model.py --prepare-only`. Use one process at a time. Default preprocessing uses two worker processes, adjustable with `--workers 1` through `--workers 4`. Allow roughly 16.4 GB per million valid structures for both the shards and memory-mapped arrays, in addition to raw and extracted files, logs and predictions.

| Extracted path | Expected contents | Role |
| --- | --- | --- |
| data/interim/3drobot/ | Per-protein folder containing native.pdb and decoys | 70% training, 15% validation, 15% internal test by unique reference sequence |
| data/interim/casp16/targets/ | Monomer reference such as T1234.pdb | External labels only |
| data/interim/casp16/predictions/ | Matching monomer predictions such as T1234TS001_1 | External candidates only |

Auto-discovery supports PDB, ENT and mmCIF, including .gz files. For 3DRobot the reference can also be named after the protein folder or contain a delimited nat, native, reference or experimental marker. Descendant folders inherit their nearest reference. CASP matches T numbers and version tags such as T1298_v1 and T1298v1 in filenames or parent folders. Predictions without a matching version are logged in issues.csv and excluded when only versioned references exist. Use a verified pairs.csv mapping to include unresolved cases. Use full monomer targets and a single release per target. Avoid mixing domain-specific targets or different prediction tracks. If names are ambiguous, supply **both sources** in `data/manifests/pairs.csv`. Each row specifies a candidate and paths relative to `data/`. This file replaces discovery.

```csv
source,target,reference,candidate
3drobot,other,interim/3drobot/other/native.pdb,interim/3drobot/other/decoy1.pdb
casp16,T1234,interim/casp16/targets/T1234.pdb,interim/casp16/predictions/T1234TS001_1
```

Review `data/processed/issues.csv` and `data/processed/index.json` after preparation. The former records rejected files and groups. The latter stores eligible target counts, partitions, sequence hashes, row ranges and a dataset fingerprint. `rows.csv` maps prediction indices to files. Never assume full archive coverage from the presence of results alone. Rerun with `--refresh` after edits to extracted data or pairs. Cache shards use file paths, sizes, modification times and preprocessing code. If the contents changed while timestamps and sizes stayed identical, move the old shard directory aside before refreshing. Freeze this cache across the study. Use a different `--tag` if the protocol changes.

## Protocol

- Use the first coordinate model and a single amino-acid chain with at least four Cα atoms. Global sequence alignment requires at least 50% reference coverage and 80% identity among paired residues. Reject references lacking long-range contacts. Missing reference pairs earn no lDDT or contact credit. RMSD uses aligned pairs.
- A fixed split seed of 42 assigns whole 3DRobot reference sequences. With 200 distinct eligible sequences this gives 140/30/30. If a 3DRobot reference sequence also occurs in CASP16, the 3DRobot copy is excluded before splitting. With 300 candidates per protein and no exclusions, the three 3DRobot partitions contain 42,000, 9,000 and 9,000 candidates. This does not exclude all homologs or near-duplicates. Inspect any unexpected exclusions before benchmarking.
- For each seed (42, 123, 456, 789, 2026), shuffle only the eligible 3DRobot training candidates once. Nested prefixes of 1,000, 5,000, 10,000, 20,000, 30,000 and the full training pool are identical across models. Normalization statistics come only from the selected prefix. The full size uses the actual training count after filtering. The runner rejects oversized requests and never tops up a subset with validation or test data.
- The first 20 models use 56 composition and geometry descriptors. The others use 64 evenly spaced Cα landmarks, repeating nearest residues on shorter chains. Structured models receive residue channels, contact or distance maps, or graphs. Graphs use a 12 Å neighborhood plus adjacent landmarks. Labels use all available reference residues. Differences between categories include representation as well as architecture.
- Primary output is pair-weighted global Cα lDDT with 15 Å reference neighborhoods and 0.5, 1, 2 and 4 Å tolerances. Other outputs are Kabsch RMSD in Å, fixed-correspondence TM and GDT-TS estimates on a 0–1 scale, and native contact recall (<8 Å, sequence separation ≥6). The TM and GDT estimates use multi-start weighted superpositions with fixed sequence mapping. They are benchmark-specific approximations, independent of official CASP scores. Do not present them as official TM-align or LGA values.
- M01–M07 use Torch for prediction and selected fitting operations, with CPU linear algebra including OLS and Huber QR. M08–M09 use scikit-learn on CPU. M10–M40 are compact PyTorch implementations, including soft NODE, sparsemax TabNet, BatchEnsemble TabM, parametric-Mish RealMLP, RBF KAN and lightweight geometric variants. These are adaptations for this benchmark. No pretrained weights or third-party architecture implementations are loaded.
- M01–M09 fit one regressor per output. Neural models learn five standardized targets jointly, with AdamW, FP32, up to 20 epochs and four epochs of patience on validation lDDT MSE. Tests only run after fitting the final model or restoring the best validation weights. Keep settings fixed after viewing external scores.
- The default device is auto. Use `--device xpu` to require XPU for eligible models, or `--device cpu` if an operator is unsupported. CPU threads default to eight. Memory requirements and XPU compatibility vary by driver and model. The graph models can be slow on the full pool. Use `--tag pilot --sizes 1000 --seeds 42 --epochs 1` for a separate short run. This pilot still scores both test sets, so prefer the synthetic smoke test for debugging.
- Stop with Ctrl+C. Repeat the same command to reuse completed configurations and resume interrupted neural training at the last completed epoch. An interrupted classical fit restarts that configuration. Local neural checkpoints are cleared once both metrics and predictions have been saved. A code, data or hyperparameter mismatch is rejected for an existing run. The default tag is benchmark.

## Run each model separately

The following commands use strict XPU mode where applicable. Run one line at a time. No comparisons are triggered.

```bash
python3 run_model.py M01 --device xpu  # Ordinary least squares
python3 run_model.py M02 --device xpu  # Ridge
python3 run_model.py M03 --device xpu  # Lasso
python3 run_model.py M04 --device xpu  # Elastic net
python3 run_model.py M05 --device xpu  # Huber
python3 run_model.py M06 --device xpu  # Random Fourier ridge
python3 run_model.py M07 --device xpu  # Nystrom kernel ridge
python3 run_model.py M08 --device cpu  # Random forest
python3 run_model.py M09 --device cpu  # Histogram gradient boosting
python3 run_model.py M10 --device xpu  # NODE
python3 run_model.py M11 --device xpu  # MLP
python3 run_model.py M12 --device xpu  # Residual MLP
python3 run_model.py M13 --device xpu  # SIREN
python3 run_model.py M14 --device xpu  # Fourier network
python3 run_model.py M15 --device xpu  # Highway network
python3 run_model.py M16 --device xpu  # TabNet
python3 run_model.py M17 --device xpu  # FT-Transformer
python3 run_model.py M18 --device xpu  # TabM
python3 run_model.py M19 --device xpu  # RealMLP
python3 run_model.py M20 --device xpu  # KAN
python3 run_model.py M21 --device xpu  # 1D CNN
python3 run_model.py M22 --device xpu  # Dilated 1D CNN
python3 run_model.py M23 --device xpu  # 1D ResNet
python3 run_model.py M24 --device xpu  # Contact map CNN
python3 run_model.py M25 --device xpu  # Distance map ResNet
python3 run_model.py M26 --device xpu  # Transformer encoder
python3 run_model.py M27 --device xpu  # Set Transformer
python3 run_model.py M28 --device xpu  # Perceiver
python3 run_model.py M29 --device xpu  # Linformer
python3 run_model.py M30 --device xpu  # Performer
python3 run_model.py M31 --device xpu  # GCN
python3 run_model.py M32 --device xpu  # GAT
python3 run_model.py M33 --device xpu  # GraphSAGE
python3 run_model.py M34 --device xpu  # GIN
python3 run_model.py M35 --device xpu  # MPNN
python3 run_model.py M36 --device xpu  # SchNet
python3 run_model.py M37 --device xpu  # EGNN
python3 run_model.py M38 --device xpu  # GVP-GNN
python3 run_model.py M39 --device xpu  # PaiNN
python3 run_model.py M40 --device xpu  # Block attention residual geometric network
```

## Compile the statistics after all models finish

```bash
python3 compare_models.py
```

The strict comparison expects 40 × 6 × 5 = 1,200 model configurations and 12,000 target-by-test evaluations. It reads only saved metrics under `results/Mxx/benchmark/` and rejects missing or duplicate configurations, mismatched protocols, inconsistent training ID hashes or panel counts. `--partial` explicitly writes incomplete results to a separate folder. Predictions stay local in `predictions/Mxx/benchmark/`.

Outputs under `results/comparison/benchmark/complete/` include `seed_metrics.csv`, `summary.csv`, `resources.csv` and `protocol.json`. Rankings use lower RMSE and relative L2 within the same test panel, target and size, separately by seed and across-seed mean. Category ranks are included. Relative L2 is a ratio. Standard deviations use the sample formula. Undefined correlations or zero-denominator metrics are blank. Top-1 regret is the mean gap to the true best candidate per protein. Top-5 success is the fraction of proteins with more than five candidates whose true best occurs among the predicted top five. Lower RMSD is preferred, higher is preferred for the other four outputs. Training time is repeated across panels, so count it once per configuration. RAM is the process high-water mark and XPU memory is peak allocated tensor memory. No report is generated.
