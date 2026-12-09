# Physics-Informed Machine Learning for Financial Market Dynamics and Risk Forecasting

MSc Physics semester project (five months). This project builds a framework that combines financial time-series analysis, physics-inspired features (entropy, Hurst exponent, diffusion scaling) and machine learning to forecast future 5-trading-day realized volatility of the S&P 500.

**Central research question:** do physics-inspired features provide a measurable out-of-sample improvement over conventional financial features in forecasting future realized volatility?

## Data
- S&P 500 Index (`^GSPC`), daily, 1 April 2011 to 1 April 2026 (3,772 trading days)
- Source: Yahoo Finance, via `python/download_sp500.py`. Raw data are **not committed**. Run the script to regenerate them.
- Full provenance, validation checks and decisions: [`docs/data_log.md`](docs/data_log.md)

## Definitions
- Daily log return: r_t = ln(P_t / P_{t-1})
- Feature: RV5_past_t = sqrt( sum_{i=0}^{4} r_{t-i}^2 )
- Target: RV_{t,t+5} = sqrt( sum_{i=1}^{5} r_{t+i}^2 ). Not annualized. All features at day t use information available up to and including day t only.

## Repository structure
```
data/raw/            raw downloads (git-ignored)
data/processed/      derived datasets (git-ignored)
mathematica/         notebooks (01 data + EDA, 02 feature engineering)
python/              download script; 01 prepare splits, 02 train baselines, 03 evaluate
results/figures/     figures
results/tables/      result tables
results/predictions/ validation and test forecasts
results/metrics/     test metrics, Diebold-Mariano tests, regime breakdown
results/models/      trained models (git-ignored)
docs/                data log, notes
```

## Reproducing the original baseline
1. `pip install yfinance pandas openpyxl`
2. `python python/download_sp500.py`, then move `SP500_2011_2026.csv` into `data/raw/`
3. Evaluate `mathematica/01_Data_Collection_and_EDA.nb` and `02_Feature_Engineering.nb` in Mathematica 13.0
4. `python -m venv .venv`, activate, `pip install -r requirements.txt`
5. `python python/01_prepare_ml_data.py`, then `02_train_baselines.py`, then `03_evaluate_models.py`

## Progress
- [x] Milestone 1: data collection, validation, log returns, stylized facts, realized volatility, target construction and aligned dataset
- [x] Feature engineering (`features_v1`, leakage-tested) and baseline ML pipeline: naive, HAR, linear, Ridge, Random Forest, XGBoost. Best test RMSE ≈ 0.77 of naive (R²_oos ≈ 0.38); see [`docs/methodology.md`](docs/methodology.md)
- [x] Development-only Ridge and XGBoost physics ablations, paired inference, regime analysis and native TreeSHAP.

## Development-only physics forecasting

Ridge had lower RMSE in all ten matched comparisons. Absolute Hurst was the only augmentation to improve both fixed and tuned XGBoost RMSE. Its tuned RMSE fell by 3.56% and variance QLIKE by 21.67%. None of the 228 paired tests passed global Holm correction at 5%.

The phase uses private development snapshots through 21 March 2023. Its clean-checkout instructions regenerate the forecast archives and boosters. The original test period was previously evaluated for Hurst alone in the physics phase and remains excluded from further development. [Results](results/tables/xgboost/physics/results.md) · [Reproduction and methods](results/tables/xgboost/physics/methodology.md) · [Implementation audit](results/tables/xgboost/physics/audit.md)

## Conventional neural forecasting

The D0–D1 checkpoint covers deterministic CPU environment verification and the five-seed conventional MLP. On 1,008 development origins, the MLP had lower QLIKE than all three conventional references, higher RMSE than Ridge and slightly lower RMSE than both XGBoost models. None of the 36 D1 DM tests passed global Holm correction at 5%. The original test period remains excluded. [D1 results](results/tables/deep_learning/d1_results.md) · [Audit](results/tables/deep_learning/d1_audit.md) · [Private inputs and reproduction](docs/deep_learning_methodology.md)

## Physics-enhanced neural forecasting

Across the same 1,008 development origins, none of the nine tuned feature augmentations improved conventional MLP RMSE or MAE. M9 reduced tuned QLIKE by 3.24%. All 42 of the 108 DM tests significant after global Holm correction favored the conventional MLP. Under the inherited D1 settings, M6 reduced RMSE by 5.18% and MAE by 0.91% while increasing QLIKE by 12.38%. The controlled and retrospective extreme-volatility comparisons are descriptive. The original test period remains excluded. [D2 results](results/tables/deep_learning/d2_results.md) · [Audit](results/tables/deep_learning/d2_audit.md) · [Reproduction](docs/d2_methodology.md)

## Conventional sequence forecasting

On 1,008 development origins, the conventional LSTM had pooled RMSE 0.0174070, MAE 0.0089651 and variance QLIKE 0.856821. Its MAE was lower than the conventional MLP’s. It beat the flattened-sequence control on RMSE in three folds, but its larger first-fold errors gave it higher pooled RMSE. None of the 48 primary DM tests passed Holm correction at 5%. These exploratory results establish no forecasting advantage from recurrence. [Results](results/tables/deep_learning/d3_results.md) · [Design and audit](docs/d3b_methodology.md) · [Integration and clean-checkout verification](docs/d3_integration.md)

## Physics-enhanced sequence forecasting

On 1,008 matched development origins, tuned diffusion reduced pooled RMSE by 0.12% while increasing MAE and variance QLIKE. Every controlled augmentation worsened all three pooled losses. None of the 48 primary DM tests passed Holm correction. D4 uses a newly trained conventional LSTM reference because matching changed the training origins. [Results](results/tables/deep_learning/d4_results.md) · [Integration review and reproduction](docs/d4_integration.md)

## Physics-guided multiscale forecasting

Shrinking the neural correction toward a fitted multiscale baseline reduced pooled variance QLIKE by 3.01% against the unregularized hybrid, with Holm significance at all four HAC bandwidths. Pooled RMSE rose by 0.81%. The generically regularized positive MLP achieved lower pooled RMSE, MAE and QLIKE than the regularized hybrid. These development results establish a loss-specific benefit. [Physical interpretation and integration review](docs/d5_integration.md) · [Complete results](results/tables/deep_learning/d5_results.md)

## Consolidated research evaluation

D6 compares 71 archived configurations on 1,008 common development scoring origins. The numerical leaders differ by loss, and the synthesis connects those results to the physics ablations, fitted model explanations and forecasting failures. The original test period remains excluded from D6.

[Model registry](results/tables/consolidated/model_registry.csv) · [Master forecasting scores](results/tables/consolidated/master_scores.csv) · [Evaluation populations](results/tables/consolidated/population_registry.csv) · [Statistical evidence](results/tables/consolidated/statistical_evidence.csv) · [Computational workload](results/tables/consolidated/computational_workload.csv)

[Explainability](results/tables/attribution/d6b_results.md) · [Robustness and failure analysis](results/tables/robustness/d6c_results.md) · [Scientific synthesis](docs/d6d_scientific_synthesis.md) · [D6 reproducibility and integration](docs/d6_integration.md)
