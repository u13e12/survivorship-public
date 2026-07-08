# Survivorship

A survivorship-bias-free machine-learning research system for U.S. equity screening.

![CI](https://github.com/u13e12/survivorship-public/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Research system only.** This is an advanced screener and research harness, not an autonomous trading system or investment product. It is shared for educational and recruiting purposes. Nothing here is investment advice.

## Overview

Survivorship ingests daily market and alternative data, engineers point-in-time features, trains gradient-boosted classifiers with walk-forward cross-validation, ranks the entire tradable universe, and publishes the top-ranked names for further research.

The system is designed around a single hard problem that most retail and even many professional pipelines get wrong: **survivorship bias**. Delisted tickers, corporate actions, and stale data are first-class concerns, not afterthoughts.

## Scale

- **7,800+ tickers** covered over ~8 years of market history
- **10M+ rows** of stitched, split-adjusted, point-in-time data
- **100+ point-in-time features** engineered from price, volume, short-interest, fails-to-deliver, earnings, and shares-outstanding data
- **10-fold walk-forward cross-validation** with lookahead gaps and multi-seed LightGBM ensembles
- **Signal-to-P&L backtesting** with transaction costs, turnover, and drawdown analysis
- **~220,000 lines of Python**, **1,700+ commits**, **80+ test files**
- Data pipeline, model training, evaluation, and reporting orchestrated through config-driven experiment designs

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Raw Ingestion  │────▶│ Feature Engineer │────▶│  Train / CV     │
│  (market + alt) │     │  (point-in-time) │     │  (LightGBM HPO) │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
┌─────────────────┐     ┌──────────────────┐              ▼
│  Google Sheets  │◀────│   Rank & Publish │◀────┌─────────────────┐
│   output view   │     │  top N per lane  │     │   Evaluate      │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Data sources

- Market data: Databento and YFinance OHLCV
- Short interest: FINRA RegSHO daily short volume, FINRA SI
- Settlement failures: SEC FTD (fails-to-deliver)
- Fundamentals / corporate actions: EDGAR filings, earnings calendars, shares outstanding

### Methodology

- **Triple-barrier labels:** each example is labeled by whether a take-profit target is hit before a stop-loss or time limit.
- **Walk-forward cross-validation:** models are trained and validated on strictly historical folds with explicit embargo/lookahead gaps to prevent leakage.
- **Multi-seed ensembles:** each experiment averages predictions across seeds to reduce variance.
- **Optuna HPO:** hyperparameter search with early stopping and budget-aware trials.
- **Multiple-testing correction:** evaluation uses deflated Sharpe-style corrections to avoid false discovery.
- **Promotion protocol:** a strict separation between discovery experiments and promotion evidence prevents overfitting the strategy catalog.

### MLOps discipline

- Daily data-update and prediction batch jobs
- Preflight and post-generation "doctor" checks
- Calibration ledgers and forward-test history
- Rollback manifests and feature-order hashing
- Telegram notifications for job status
- Separate deployment profiles for research, staging, and production

## Tech stack

- **Languages:** Python, SQL, TypeScript, Google Apps Script
- **ML:** LightGBM, XGBoost, scikit-learn, Transformers/Hugging Face, Optuna
- **Data:** Pandas, NumPy, Databento, YFinance, dbt, Snowflake, Dagster, Hex, Hightouch
- **Orchestration:** config-driven experiment runners, scheduled batch jobs, CI-style validation
- **Outputs:** Google Sheets, Notion, Telegram

## Repository structure

```
public-release/
├── README.md
├── LICENSE
├── configs/
│   └── example.json          # sanitized experiment config
├── docs/
│   └── ARCHITECTURE.md       # system design notes
├── src/
│   └── survivorship/
│       ├── config.py         # experiment config loading and validation
│       ├── data/
│       │   ├── ingestion.py  # abstract data source framework
│       │   └── quality.py    # preflight data-quality doctor checks
│       ├── experiment.py     # config-driven experiment runner
│       ├── features.py       # point-in-time feature patterns
│       ├── labels.py         # triple-barrier label logic
│       ├── models.py         # multi-seed LightGBM ensemble harness
│       ├── registry.py       # feature registry and scoring-time hashing
│       ├── validation.py     # walk-forward CV framework
│       ├── evaluation.py     # model evaluation helpers
│       └── backtest.py       # signal-to-P&L backtest simulator
├── tests/
│   └── ...                   # pytest suites covering all modules
└── examples/
    ├── sample_pipeline.py    # minimal end-to-end toy example
    ├── full_framework_demo.py # config + ingestion + quality + CV demo
    └── backtest_demo.py      # signal backtest demo
```

This repository contains a sanitized subset of the framework. The operational data, model artifacts, tuned hyperparameters, prediction history, and strategy-specific configs remain private.

## Example usage

See `examples/sample_pipeline.py` for a minimal, fully synthetic end-to-end run, `examples/full_framework_demo.py` for a demo that wires together config loading, data ingestion, quality checks, feature registration, and walk-forward CV, or `examples/backtest_demo.py` for signal-to-P&L simulation:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python examples/sample_pipeline.py
python examples/full_framework_demo.py
python examples/backtest_demo.py
```

Run the tests:

```bash
pytest tests/
```

## Why publish this?

This repo is shared as a public credential: evidence that the author can design, build, and operate a non-trivial ML data pipeline from ingestion through evaluation and backtesting. The full system remains private.

## License

MIT. See [LICENSE](LICENSE).
