# Label design and Medicare fraud models: a time-correct benchmark

This repository holds the code for the paper:

> Lokesh Reddy Chirra, Srikanth Reddy Maddika. *Label Design Decides What Medicare Fraud Models Appear to Detect: A Time-Correct Benchmark for Part D Prescribers.* Manuscript in preparation, 2026.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24989631.svg)](https://doi.org/10.5281/zenodo.24989631)

The study links public Medicare Part D prescriber files (2018-2022) with the federal exclusion list (OIG LEIE) and asks how well models flag prescribers who are excluded *later*. It compares a faithful copy of the label and split rules used in earlier studies with time-correct designs that use only information available before the outcome. It trains logistic regression, LightGBM, three deep tabular models and a positive-unlabelled variant under an equal tuning budget. It repeats the main analyses on Medicare Part B data. All numbers in the paper are produced by the scripts here from the public files.

The study plan, written before any model was trained, and every later change with its date are in [docs/protocol.md](docs/protocol.md).

## Requirements

- Python 3.12 (the paper used 3.12.9). A CPU is enough; no GPU was used.
- About 16 GB RAM and 15 GB of free disk space (raw and processed data about 9 GB, results about 1 GB).
- Packages: `pip install -r requirements.txt`. PyTorch was the CPU build; install it from the PyTorch index if pip cannot find it:
  `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`

All commands below run from the `code/` folder.

## 1. Download the data

```bash
python download_data.py --source partd   # CMS Part D Prescribers by Provider, 2018-2022 (about 3.4 GB)
python download_data.py --source partb   # CMS Physician & Other Practitioners by Provider, 2018-2022 (about 2.3 GB)
python download_data.py --source leie    # OIG exclusion list, UPDATED.csv (about 11 MB)
```

The script pauses between files because data.cms.gov rate-limits downloads, and it resumes partial files. It writes a `manifest.json` with the size and SHA-256 of each file. [data/README.md](data/README.md) lists the checksums of the files used in the paper.

The exclusion list is replaced every month and drops people who were reinstated. A new download will therefore not match the paper's snapshot (2026-11-17) exactly. CMS also re-issues its files from time to time. If a link fails, find the same dataset title in https://data.cms.gov/data.json and pass the new link with `--url`.

## 2. Build features and labels

```bash
python prepare_data.py          # Part D feature tables, 2018-2022 (2018 is used only for year-over-year change)
python labels.py                # exclusion labels for feature years 2019-2022
python partb_prepare.py         # Part B feature tables and labels
```

Names, street addresses and NPIs are never used as model inputs. NPIs are kept only to link the files.

## 3. Tuning (optional)

```bash
python tune.py --threads 10
```

This runs 6 random configurations for each of LightGBM, MLP, ResNet-MLP and FT-Transformer, chosen on design B validation AUROC, and writes `config_v3.json`. The file used in the paper is already included, so this step can be skipped. It took about 75 minutes on a 12-core CPU.

## 4. Run the experiments

```bash
# Main designs, all models, 5 seeds (about 3 hours)
python run_all.py --config config_v3.json --out-root ../results_v3 --designs A B Btraj --models logreg lightgbm mlp resnet ft nnpu --n-boot 200
# Prior-work, release-aligned and ablation designs, LightGBM (about 2 hours)
python run_all.py --config config_v3.json --out-root ../results_v3 --designs Afau Agrp Brel Btrajrel Bnosens Btrajnosens --n-boot 200
# Simple baselines
python baselines.py --out-root ../results_v3
# Part B replication (about 3 hours, then about 1.5 hours for the prior-work designs)
python run_all.py --dataset partb --config config_v3.json --designs A B Btraj Brel --models logreg lightgbm mlp resnet ft nnpu --n-boot 200
python run_all.py --dataset partb --config config_v3.json --designs Afau Agrp --n-boot 200
python baselines.py --dataset partb
```

`run_all.py` skips runs that have already finished, so it can be stopped and restarted. Each run folder holds `metrics.json`, `preds.npz` (test scores, no identifiers) and `boot.npz`.

The supplement compares the tuned deep models with an earlier default recipe. To rebuild that comparison, also run the grid with `config_v2.json` into `../results`.

## 5. Statistics and extra analyses

```bash
python reanalyse.py --root v3=../results_v3 --root v2=../results --dataset partd --out ../results_v3/shared --threads 8
python extra_analyses.py --root ../results_v3
python reanalyse.py --root ../partb_run/results --dataset partb --out ../partb_run/results/shared --threads 8
python btraj_refit.py
```

`reanalyse.py` draws one shared set of row-level bootstrap weights (1,000 replicates) used for every model, seed and design. It reports seed-averaged metrics with 95% confidence intervals and paired differences with Holm-adjusted p-values for the confirmatory tests. Part D took about 25 minutes and Part B about 30 minutes.

## 6. Numbers, tables and figures

```bash
python make_numbers.py --partb-root ../partb_run/results   # manuscript/numbers.tex: every number cited in the paper
python make_tables.py  --partb-root ../partb_run/results   # manuscript/tables/
python make_figures.py --partb-root ../partb_run/results   # figures/ (PDF and 300-dpi PNG)
```

| Paper | File |
|---|---|
| Graphical abstract | `graphical_abstract` |
| Figure 1 | `fig1_design` |
| Figure 2 | `fig2_pipeline` |
| Figure 3 | `fig3_label_designs` |
| Figure 4 | `fig5_trajectory` |
| Figure 5 | `fig4_auditor` |
| Figure 6 | `fig7_calibration` |
| Figure 7 | `fig8_fairness` |
| Figure 8 | `fig6_families` |
| Figures S1-S6 | `figS4_tuning`, `figS1_deep_v2_vs_v3`, `figS2_partb_replication`, `figS3_sensitivity`, `figS6_models_by_design`, `figS5_time_to_exclusion` |

## Code map

| File | Role |
|---|---|
| `common.py` | Paths, config loading, logging |
| `download_data.py` | Downloads the public files and records checksums |
| `prepare_data.py`, `labels.py`, `partb_prepare.py` | Feature tables and exclusion labels |
| `data.py`, `design_params.json` | The study designs (splits, label windows, release dates) |
| `models.py` | Logistic regression, LightGBM, MLP, ResNet-MLP, FT-Transformer, nnPU |
| `tune.py`, `tune_space.json`, `config_v3.json` | Equal-budget tuning and the chosen settings |
| `run_all.py`, `baselines.py` | Experiment grid and simple baselines |
| `evaluate.py`, `reanalyse.py`, `reanalyse_pairs.json` | Metrics, shared bootstrap, paired tests |
| `extra_analyses.py`, `family_groupings.json`, `btraj_refit.py` | Calibration, fairness, exclusion-type and importance analyses |
| `resultsio.py`, `make_numbers.py`, `make_tables.py`, `make_figures.py`, `figstyle.py` | Paper outputs |

## Ethics

The data are public and de-identified at the patient level. Prescriber files are published by CMS, and the exclusion list is published by HHS-OIG. No prescriber is named in the paper, the figures or any saved output; only aggregates and anonymous scores are written. A high score is a reason for a closer look, not evidence of fraud, and exclusion is an administrative sanction, not a finding of fraud.

## Citation

If you use this code, please cite the paper and the archived code: Chirra LR, Maddika SR. medicare-exclusion-label-design (software). Zenodo. https://doi.org/10.5281/zenodo.24989631 (all versions; version 1.0.0 is https://doi.org/10.5281/zenodo.24989632). See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
