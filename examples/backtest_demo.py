"""Backtest demo using random signals.

This demonstrates the signal-to-P&L machinery on synthetic data. In production,
signals come from model predictions; random signals are used here so the demo
is self-contained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from survivorship.backtest import SignalBacktester, generate_random_signals


def make_prices(n_days: int = 500, n_tickers: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    returns = rng.normal(0.0003, 0.016, size=(n_days, n_tickers))
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(
        prices,
        index=dates,
        columns=[f"TICK{i:03d}" for i in range(n_tickers)],
    )


def main() -> None:
    prices = make_prices()
    signals = generate_random_signals(prices)

    print("Running long-only backtest with random signals...")
    backtester = SignalBacktester(
        mode="long_only",
        top_n=5,
        rebalance_freq="W-FRI",
        transaction_cost=0.001,
    )
    result = backtester.run(prices, signals)

    print(f"Periods: {result.n_periods}")
    print(f"Total return: {result.total_return:.2%}")
    print(f"Annualized return: {result.annualized_return:.2%}")
    print(f"Annualized volatility: {result.annualized_volatility:.2%}")
    print(f"Sharpe ratio: {result.sharpe_ratio:.2f}")
    print(f"Max drawdown: {result.max_drawdown:.2%}")
    print(f"Mean turnover: {result.turnover_mean:.2%}")
    print(f"Mean positions held: {result.n_positions_mean:.1f}")


if __name__ == "__main__":
    main()
