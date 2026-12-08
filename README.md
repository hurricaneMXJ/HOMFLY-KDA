# HOMFLY-KDA

**Title** - Multiscale HOMFLY Polynomial Model for Protein Flexibility Analysis.

**Authors** - Xuejiao Mao, Fengchun Lei, Ruzhi Song, Fengling Li, Jie Wu and Liyuan Ma

This repository contains code and data for multiscale HOMFLY feature generation and crystallographic B-factor modeling. It supports within-protein Lasso fitting and protein-level cross-validation using random forests (RF) and gradient boosting decision trees (GBDT). Precomputed features are included for model fitting and prediction.

## Installation

The code was tested with Python 3.14. Install the dependencies with:

```bash
python -m pip install -r codes/requirements.txt
```

## Datasets

| Experiment | Full set | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Lasso fitting | 364 | 33 | 36 | 35 |
| Blind prediction | 347 | 30 | 36 | 34 |

PDB structures are stored in `datasets/raw_pdb/`. Protein lists are provided in `datasets/rosters/lasso/` and `datasets/rosters/blind/`. Each size group is a subset of its corresponding full set.

Precomputed features are provided in `features/within_protein/` and `features/blind/`. Auxiliary features are available as CSV tables in `features/auxiliary_csv/`.

## Usage

Run the following commands from the repository root.

### 1. Generate HOMFLY features (optional)

Skip this step if using the supplied features.

```bash
python codes/run_features.py
```

This command prepares structures and generates HOMFLY features for all 364 proteins, saving NPZ files to `../homfly_generated/all364/npz/`. Use `--dataset Small`, `--dataset Medium` or `--dataset Large` to process a subset.

### 2. Within-protein Lasso fitting

```bash
python -B codes/fit_bfactor.py --dataset All364 --output ../homfly_lasso364
```

Use `--dataset Small`, `--dataset Medium` or `--dataset Large` to process a subset, or `--protein 1ABA` for a single protein. Specify a new output directory for each run.

Fitting follows the procedure described in the paper, with per-protein feature standardization and a fixed Lasso penalty of 0.16.

### 3. Blind prediction

```bash
python -B codes/blind_prediction.py --dataset 347 --model RF --mode H45_A12 --scheme 10fold --output ../homfly_blind_rf
```

This command uses 45 HOMFLY features and 12 auxiliary features for RF prediction with protein-level ten-fold cross-validation.

| Option | Choices |
|---|---|
| `--dataset` | `347`, `Small`, `Medium`, `Large` |
| `--model` | `RF`, `GBDT` |
| `--scheme` | `10fold`, `LOPO` |

Specify a new output directory for each run. Cross-validation uses the saved protein-level splits. Feature definitions and model parameters are provided in `codes/blind_config.json`. Outputs include predictions, per-protein metrics and a summary.

## Citation

Xuejiao Mao, Fengchun Lei, Ruzhi Song, Fengling Li, Jie Wu and Liyuan Ma. **Multiscale HOMFLY Polynomial Model for Protein Flexibility Analysis**.
