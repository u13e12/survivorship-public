# Survivorship Architecture

This document describes the high-level design of the Survivorship research system. It is intentionally framework-level; operational data paths, tuned parameters, and strategy lanes are kept private. The public code covers the ingestion interface, quality checks, config and experiment runner, features, labels, cross-validation, the feature registry, evaluation, and backtesting. Vendor loaders, corporate-action handling, hyperparameter search, publication, and the operational safeguards described below are part of the private system only.

## Design principles

1. **Survivorship bias is a first-class problem.** Delisted companies, mergers, spin-offs, and historical symbol changes are tracked explicitly. Any row used for training or scoring must be reconstructible as-of the date it was observed.
2. **Point-in-time everything.** Features, labels, and universe membership are computed using only information available at the reference timestamp.
3. **Leakage is the enemy.** Cross-validation folds are separated by embargo and lookahead gaps. Corporate actions are split-adjusted with provenance tracking.
4. **Config-driven experiments.** Every training run, prediction run, and backtest is described by a versioned config that pins data, features, model, and evaluation settings.
5. **Evidence before promotion.** A discovery result is not promoted until it passes a separate, stricter forward-test and calibration protocol.

## Ingestion layer

Raw data lands in vendor-specific namespaces. The public framework defines an abstract `DataSource` interface plus generic CSV and synthetic reference loaders. Operational loaders cover Databento, YFinance, FINRA RegSHO, SEC FTD, EDGAR, and others.

Each source normalizes to a common schema:

- `timestamp` / `date`
- `ticker` (as-of ticker)
- `permno` or similar persistent identifier when available
- `open`, `high`, `low`, `close`, `volume`
- source-specific fields (short volume, fails-to-deliver, shares outstanding, etc.)

Corporate actions and symbol histories are merged so that any historical row can be mapped back to the tradable symbol at that time.

## Quality checks

A configurable `DataDoctor` runs preflight checks before training or prediction: required columns, duplicate keys, staleness, missingness, non-positive prices, date gaps, and extreme price jumps. Failed error-level checks halt the pipeline; extreme price jumps are a warning by default, because real prices sometimes do move that much.

## Config and experiment runner

Experiments are defined by JSON configs that pin data, features, labels, CV, model, and output settings. `ExperimentConfig` validates the config at load time. `ExperimentRunner` orchestrates the full train/eval loop across walk-forward folds.

## Feature engineering

Features are grouped into categories such as:

- Price-derived: returns, moving averages, momentum, volatility regimes
- Volume-derived: relative volume, turnover, volume trends
- Short-interest and settlement: short-volume ratios, fails-to-deliver dynamics
- Fundamental / corporate: shares-outstanding changes, earnings proximity

All features are computed point-in-time with explicit lookback windows. Staleness checks and fail-closed guards prevent forward-looking or stale data from entering the pipeline.

## Labeling

The primary label is a triple-barrier outcome:

- **1** if the take-profit barrier is hit before the stop-loss or time-limit barrier
- **0** otherwise

Barriers are computed on adjusted prices, and the label horizon is chosen to match the intended holding period of the strategy lane.

## Cross-validation

Models are evaluated with walk-forward cross-validation:

1. Group rows by date. Splits are made on the sorted unique dates, not on row positions, so a panel with many tickers per date can arrive in any row order and no date ever appears on both sides of a fold.
2. Cut the dates into consecutive blocks. Each fold tests on one block and trains on an expanding or rolling window of earlier dates.
3. Leave out a lookahead gap of whole dates before each test block, at least as long as the label horizon, so training labels cannot see into the test period. Config loading rejects a shorter gap.
4. Leave out an extra embargo of dates on top of the gap.
5. Train each fold over several seeds and average predictions.

## Feature registry

A `FeatureRegistry` assigns stable names to feature builders, computes a deterministic hash of the feature set, and validates that scoring data matches the training feature order. This prevents silent mismatches when models are promoted to production scoring.

## Modeling

LightGBM is the primary learner. Hyperparameters are searched with Optuna under cross-validation. Multiple seeds are averaged to reduce variance. Feature importance, calibration, and per-fold metrics are logged to a ledger.

## Evaluation

- Per-fold AUC, precision, recall, log-loss
- Threshold-independent metrics where appropriate
- Deflated Sharpe-style correction for multiple strategy lanes
- Forward-test ledger comparing out-of-sample predictions to realized outcomes

## Backtesting

A lightweight signal-to-P&L simulator converts model predictions into equal-weighted long-only or long-short portfolios. It accounts for transaction costs, turnover, and rebalancing frequency, and reports total return, Sharpe ratio, and maximum drawdown. This is used for sanity-checking signals and comparing strategy lanes, not for live execution.

## Publication

Top-ranked names per strategy lane are published to a Google Sheet for manual review. The sheet is refreshed by a scheduled batch job. Notifications report success, failure, or data-quality alerts.

## Operational safeguards

- **Doctor checks:** preflight validations run before training or prediction to catch data staleness, schema drift, or missing symbols.
- **Calibration ledger:** tracks predicted probability bins against realized hit rates over time.
- **Rollback manifest:** allows reverting to a previously promoted model if a new model degrades.
- **Feature hashing:** ensures that a model is scored with the exact feature order it was trained on.

## Technology notes

The system is built primarily in Python. Heavy data operations use Pandas and NumPy; larger workloads move toward chunked processing or database-backed engines. Orchestration is a mix of scheduled jobs and config-driven CLI runners. Tests cover data contracts, feature logic, CV splits, and label correctness.
