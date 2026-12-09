# XGBoost GLMNet Housing Price Prediction

Predicts log-transformed `Sale_Price` on the Ames, Iowa housing dataset across 10 fixed train/test splits (held-out row indices supplied in `project1_testIDs.dat`), scored by RMSLE.

## Team

Mohammad Hassanpour ([@mohassan99](https://github.com/mohassan99)), Jason Young, Unnati Narang

## Approach

Two models trained per split and compared head-to-head:

1. **GLMNet** elastic-net (`alpha = 0.2`, `lambda.min` chosen by `cv.glmnet`) on a heavily-pruned, winsorized, k-dummy-encoded feature set.
2. **XGBoost** (`max_depth = 6`, `eta = 0.05`, `nrounds = 5000`, `subsample = 0.5`) on a lighter pruning.

The target is `log(Sale_Price)`; predictions are exponentiated back to dollars before output.

### Key decisions

- **k (not k−1) dummy encoding**: standard Lasso practice is to keep one reference level per categorical, but here we generate all k indicators so that L1 regularization can prune *individual categories* rather than being forced to retain a baseline. The design matrix becomes collinear, which GLMNet handles via its built-in redundancy filtering.
- **Winsorization at 95th percentile** for long-tailed numeric features (e.g., `Lot_Area`, `Gr_Liv_Area`, `Garage_Area`) on the GLMNet path. Rationale: contribution of these features plateaus at the upper tail, so capping prevents extreme observations from dominating the fit.
- **Asymmetric level reconciliation**: drop categorical columns where the test set has levels unseen in training; pad training-only levels with zero-valued columns in the test set.
- **Separate feature sets per model**: variables removed for GLMNet for interpretability reasons hurt XGB performance, so we kept the broader feature set for XGB.

## Files

- **`mymain.R`** — main pipeline. Loads `train.csv` / `test.csv`, preprocesses, fits both models, writes predictions to `mysubmission1.txt` (GLMNet) and `mysubmission2.txt` (XGB).
- **`csv_gen.R`** — builds one train/test split from `Ames_data.csv` and `project1_testIDs.dat` (10-column matrix of held-out row indices).
- **`benchmark.R`** — computes RMSLE between predictions and `test_y.csv`.
- **`TEAM_REPORT.md`** — team report with methodology and per-split results.

## Reproduction

```r
# 1. Generate split (edit j in csv_gen.R for split index 1–10)
source("csv_gen.R")

# 2. Fit and predict
source("mymain.R")

# 3. Score
source("benchmark.R")
```

Requires `glmnet`, `xgboost`, `fastDummies`.

## Results

Average RMSLE 0.132 (GLMNet) / 0.126 (XGB) across the 10 splits. See `TEAM_REPORT.md` for per-split numbers.

## Data and reports

`Ames_data.csv` and `project1_testIDs.dat` are not included in this repo. To reproduce, place them in the repo root before running.
