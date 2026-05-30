# Project 1: Predict the Housing Prices in Ames

**Fall 2022 — STAT 542 — Team Report**

| Name | NetID |
|---|---|
| Mohammad Hassanpour | mh57 |
| Jason Young | jasony6 |
| Unnati Narang | unnati |

---

## Methodology

We switched to XGBoost. Before calling XGBoost, XGBoost requires a numerical matrix without factors (rather than a data frame), so we changed the X matrix to a numerical matrix. This meant we had to generate k binary variables for each categorical variable with k levels. We generated k, **not k–1**, dummy variables so that a sparse coefficient vector would be chosen when we tried Lasso. This means the design matrix was collinear, but GLMNet removes redundant features.

### Features dropped (fewer levels in training than in testing)

These features had fewer levels in the training data set than in the testing dataset, so we dropped them:

- `MS_SubClass`
- `Mas_Vnr_Type`
- `Kitchen_Qual`
- `Misc_Feature`
- `Neighborhood`
- `Sale_Type`

### All-zero columns added for missing test levels

We added all-zero-valued columns for those levels of the following categorical features that were **not in the test data** for `MS_Zoning`:

- `Utilities`, `Lot_Config`, `Condition_1`, `Roof_Matl`, `Heating`, `Heating_QC`, `Electrical`, `Functional`, `Pool_QC`

### Features removed for GLMNet

- `Utilities`, `Condition_2`, `Roof_Matl`, `Heating`, `Pool_QC`, `Misc_Feature`, `Low_Qual_Fin_SF`, `Pool_Area`, `Longitude`, `Latitude`, `PID`, `Street`, `Sale_Price`

Many of these variables have no logical connection to sale price. Interestingly, when many of these variables were removed for XGB, performance worsened.

### Features removed for XGB

- `PID`, `Sale_Price`

### Winsorized variables (capped at 95th percentile)

The following variables were Winsorized for GLMNet. The values were capped at their 95th percentile under the assumption that the impact effect would plateau at this point:

- `Lot_Frontage`, `Lot_Area`, `Mas_Vnr_Area`, `BsmtFin_SF_2`, `Bsmt_Unf_SF`, `Total_Bsmt_SF`, `Second_Flr_SF`, `First_Flr_SF`, `Gr_Liv_Area`, `Garage_Area`, `Wood_Deck_SF`, `Open_Porch_SF`, `Enclosed_Porch`, `Three_season_porch`, `Screen_Porch`, `Misc_Val`

## Findings

The first five splits performed significantly better than the second five, as expected.

Removing the same variables that were removed from GLMNet for intuitive reasons from the XGB model caused XGB to perform worse.

## Results

Runtime and RMSE performance for GLMNet and XGB models across the 10 training/test splits:

| Split (j) | GLMNet time (s) | GLMNet RMSE | XGB time (min) | XGB RMSE |
|---|---|---|---|---|
| 1 | 0.784 | 0.120 | 1.310 | 0.110 |
| 2 | 0.439 | 0.125 | 1.060 | 0.121 |
| 3 | 0.838 | 0.131 | 1.271 | 0.114 |
| 4 | 0.744 | 0.127 | 1.048 | 0.115 |
| 5 | 0.544 | 0.119 | 1.041 | 0.111 |
| 6 | 0.659 | 0.168 | 1.171 | 0.166 |
| 7 | 0.681 | 0.134 | 1.301 | 0.134 |
| 8 | 0.889 | 0.125 | 1.324 | 0.129 |
| 9 | 0.514 | 0.140 | 1.056 | 0.132 |
| 10 | 0.606 | 0.130 | 1.098 | 0.127 |

System: Seed = 1234.

---

*Original report file: `Project1Report.pdf` / `Project1Report.docx` in the team Drive. Methodology section transcribed here for portability; original binary PDF/DOCX may also be present in the repo as `Project1Report.pdf` / `.docx` once added locally.*
