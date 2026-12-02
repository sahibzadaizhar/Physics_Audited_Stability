# Project 4: Physics-Audited Stability & Property Modeling on JARVIS-3D (`dft_3d`)

## Overview

This project builds a domain-aware machine learning pipeline on the **JARVIS-3D (`dft_3d`)** first-principles dataset (**93,902** raw entries) to predict bulk formation energy (`formation_energy_peratom`, in eV/atom) while enforcing physical data hygiene and diagnosing errors across thermodynamic stability and electronic regimes. Rather than treating tabular DFT descriptors as black-box inputs, the workflow audits elastic moduli for unphysical negative values, benchmarks distinct model families, and examines how error behaves across physical regimes.

## What This Project Covers

* **Physics & Data Audit:** Inspects **93,902** raw `dft_3d` records, identifies **290** negative bulk moduli (`bulk_modulus_kv < 0`), **2,423** negative shear moduli (`shear_modulus_gv < 0`), and **2,441** entries with either negative modulus, and filters from **26,191** complete-case entries to **24,253** mechanically non-negative entries (**7.40%** removed, **92.60%** retained, including **3,845** near-hull entries with `ehull <= 0.20 eV/atom`).
* **Leakage-Safe Model Benchmarking:** Evaluates `HistGradientBoostingRegressor`, `MLPRegressor`, and `ElasticNet` inside `scikit-learn` pipelines (`SimpleImputer` + `StandardScaler`) on an 80/20 holdout split (**n = 4,851** test samples).
* **GridSearchCV & Diagnostic Visualizations:** Tunes a `QuantileTransformer` + `SelectKBest` + `MLPRegressor` pipeline via 3-fold cross-validation (`project4_cell3_mlp_grid.png`) and generates regime-level error diagnostics (`project4_stability_regime_mae.png`).
* **Physical Regime Error Breakdown:** Evaluates errors across convex-hull stability (`ehull`) and electronic (`optb88vdw_bandgap`) regimes to understand where predictions are most reliable and where dispersion is wider.

## Key Results (`n = 4,851` Holdout Test Set)

| Model | Test MAE (eV/atom) | Test RMSE (eV/atom) | Test R² |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting** | **0.4387** | **0.6071** | **0.6052** |
| MLPRegressor | 0.4575 | 0.6253 | 0.5812 |
| ElasticNet | 0.5729 | 0.7643 | 0.3744 |

* **Stability Regime (`HistGradientBoosting`):** Lowest error for near-stable materials (`ehull <= 0.05`: **MAE = 0.3874 eV/atom**, **Median AE = 0.2774 eV/atom**, `n = 553`) compared to high-`ehull` entries (`> 0.20`: **MAE = 0.4458 eV/atom**, **Median AE = 0.3243 eV/atom**, `n = 4,046`, a **+0.0584 eV/atom** / **+15.07%** increase in MAE).
* **Electronic Regime (`HistGradientBoosting`):** Nearly consistent mean error between metallic/narrow-gap (`optb88vdw_bandgap <= 0.05 eV`: **MAE = 0.4359 eV/atom**, **Median AE = 0.3088 eV/atom**, `n = 3,307`) and semiconducting/insulating materials (`> 0.05 eV`: **MAE = 0.4446 eV/atom**, **Median AE = 0.3455 eV/atom**, `n = 1,544`, a **0.0087 eV/atom** difference).

## Why It Matters for Materials Research

Fast, physics-audited ML models help screen and organize large first-principles databases before committing compute to expensive electronic-structure calculations—while regime-level error analysis highlights where structural or compositional detail beyond summary descriptors is needed.
