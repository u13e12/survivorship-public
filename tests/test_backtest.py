"""Tests for the backtesting module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from survivorship.backtest import SignalBacktester, generate_random_signals


def _make_prices(n_days: int = 100, n_tickers: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    returns = rng.normal(0.0002, 0.01, size=(n_days, n_tickers))
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(
        prices,
        index=dates,
        columns=[f"TICK{i:03d}" for i in range(n_tickers)],
    )


def test_backtest_runs_long_only():
    prices = _make_prices()
    signals = generate_random_signals(prices)
    backtester = SignalBacktester(mode="long_only", top_n=3, rebalance_freq="W-FRI")
    result = backtester.run(prices, signals)

    assert result.n_positions_mean > 0
    assert len(result.returns) == len(prices)
    assert -1.0 < result.max_drawdown <= 0.0
    assert isinstance(result.equity_curve, pd.Series)


def test_backtest_runs_long_short():
    prices = _make_prices()
    signals = generate_random_signals(prices)
    backtester = SignalBacktester(mode="long_short", top_n=2, rebalance_freq="W-FRI")
    result = backtester.run(prices, signals)

    # Gross exposure should be close to 1.0 on average.
    gross_exposure = result.positions.abs().sum(axis=1).mean()
    assert gross_exposure > 0.8


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        SignalBacktester(mode="invalid")


def test_transaction_costs_reduce_returns():
    prices = _make_prices()
    signals = generate_random_signals(prices)

    cheap = SignalBacktester(transaction_cost=0.0, rebalance_freq="W-FRI", top_n=3)
    expensive = SignalBacktester(transaction_cost=0.01, rebalance_freq="W-FRI", top_n=3)

    cheap_result = cheap.run(prices, signals)
    expensive_result = expensive.run(prices, signals)

    assert expensive_result.total_return <= cheap_result.total_return


def test_empty_backtest_raises():
    prices = pd.DataFrame()
    signals = pd.DataFrame()
    backtester = SignalBacktester()
    with pytest.raises(ValueError):
        backtester.run(prices, signals)
