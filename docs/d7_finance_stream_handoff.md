# D7 finance, econometrics and Mathematica handoff

This checklist describes the evidence needed from the separate research stream. Completion and availability should be recorded when the evidence is received. A D7 comparison should start by agreeing on the forecast estimand and the scoring population.

| Evidence required | Contents to provide |
|---|---|
| Dataset and coverage | Instrument, vendor or provenance, licensing, adjusted-price convention, close and timezone, coverage, missing sessions and filters, development cutoff, train/validation/scoring windows, private snapshot digest and public aggregate dimensions. |
| Targets and units | Return convention, forecast origin and information cutoff, horizon, exact realized proxy, realized variance versus volatility, unit scaling, annualization, and any horizon conversion for conditional variance. Include an example of the date and horizon alignment using a synthetic row. |
| GARCH-family specifications | Full mean and variance equations, innovation distribution, asymmetric terms, parameter restrictions, starting variance and initialization, and the method for multi-step prediction. Identify every candidate actually considered and define baseline IDs. |
| Parameter estimation | Likelihood or objective, optimizer and convergence criteria, starting values, parameter bounds, transformations, failed fits and fallback rules. Provide estimates, uncertainty diagnostics and selection criteria by training partition. |
| Chronological evaluation | Expanding or rolling windows, refit schedule, purge, data available at each origin, tuning against inner validation only where applicable, and handling for missing sessions and all failed forecast origins. |
| Volatility and financial risk | Report volatility RMSE/MAE and variance QLIKE when comparable. For VaR and ES record tail level, loss or return sign, forecast horizon and scoring/backtest definition. Keep financial risk metrics separate from the common volatility endpoints. |
| Regime analysis | Threshold definition, calibration population and membership information date. Separate observable regimes from future-outcome extremes, especially with overlapping horizons. |
| Mathematica notebooks and code | Source notebooks or packages, Mathematica/kernel and package versions, evaluation order, input dependencies, seeded randomness, and export commands. Exclude protected data, confidential outputs and machine-specific paths. |
| Forecast archives | Private per-origin ledger with model ID, trading-session position, fold, horizon and units, forecast, matched target and failure status. Include checksum and schema. Share aggregate comparisons publicly. |
| Diagnostics and model results | Residual and squared residual dependence, stability/convergence, innovation distribution checks, relevant volatility or risk backtests, pooled and fold scores, missing counts, relevant uncertainty and negative findings. |
| Statistical comparisons | Paired loss definitions and direction, common origin set, handling of overlapping horizons and gaps, HAC bandwidth and block rules, multiplicity family, and pointwise or simultaneous interval convention. Supply pre-existing results and identify exploratory comparisons. |
| Reproducibility and limitations | Source revision, input and artifact hashes, exact execution sequence, notebook and environment setup, provenance restrictions, remaining coverage limitations and the status of independent reruns. |

## Comparisons against ML forecasts

1. Match instrument, information at the forecast origin, next-five-session target, trading-session positions, fold and target values before comparing. Resolve differing annualization or forecast units through a documented transformation. For volatility comparisons, convert compatible conditional variance forecasts to five-session decimal volatility and record the estimand implied by the square root.
2. Preserve the original-test exclusion for this analytical comparison. If the streams use different coverage, document and verify the eligible intersection before producing paired results. Keep the original phase scores separate. Shared scoring origins leave training populations, lookbacks and tuning procedures as comparability limits.
3. For a comparable descriptive review use the frozen raw volatility RMSE and MAE and variance QLIKE with the existing positive volatility floor before squaring. Preserve negative forecasts and missed origins in the audit trail. Use selected forecast comparisons with prespecified denominators. VaR and ES require matching tail definitions and endpoints of their own.
4. Keep aggregate outputs and methodological documentation eligible for public review. Exchange observation-level files privately under the source terms. Treat any new hypothesis family or paired inference as a separate D7 decision.

[ML populations](../results/tables/consolidated/population_registry.csv) · [Target and comparison rules](d6a_methodology.md) · [Frozen robust scoring conventions](d6c_methodology.md) · [D7 resource index](d7_report_resource_index.md)
