"""Simple portfolio backtesting utilities.

This module provides a lightweight signal-to-P&L simulator for evaluating
predicted rankings or binary signals in a realistic, transaction-cost-aware
setting. It is intentionally generic and does not implement any live strategy
or strategy-specific position sizing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Summary statistics from a backtest run."""

    start_date: pd.Timestamp
    end_date: pd.Timestamp
    n_periods: int
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    turnover_mean: float
    n_positions_mean: float
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.DataFrame


class SignalBacktester:
    """Backtester that converts model signals into equal-weighted positions.

    Parameters
    ----------
    mode : {"long_only", "long_short"}, default "long_only"
        Position construction mode.
    top_n : int, default 10
        Number of top-ranked names to hold each period.
    rebalance_freq : str, default "W-FRI"
        Pandas date offset string for rebalancing frequency.
    transaction_cost : float, default 0.001
        One-way transaction cost as a fraction of traded notional.
    """

    def __init__(
        self,
        mode: Literal["long_only", "long_short"] = "long_only",
        top_n: int = 10,
        rebalance_freq: str = "W-FRI",
        transaction_cost: float = 0.001,
    ) -> None:
        if mode not in {"long_only", "long_short"}:
            raise ValueError("mode must be 'long_only' or 'long_short'")
        self.mode = mode
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.transaction_cost = transaction_cost

    def run(
        self,
        prices: pd.DataFrame,
        signals: pd.DataFrame,
    ) -> BacktestResult:
        """Run a backtest given price and signal panels.

        Parameters
        ----------
        prices : pd.DataFrame
            Panel of prices indexed by date, columns by ticker.
        signals : pd.DataFrame
            Panel of signals indexed by date, columns by ticker. Higher values
            indicate stronger expected performance.

        Returns
        -------
        BacktestResult
        """
        prices = prices.sort_index()
        signals = signals.sort_index()

        # Align to common dates.
        common_dates = prices.index.intersection(signals.index)
        if len(common_dates) == 0:
            raise ValueError("No common dates between prices and signals.")

        prices = prices.loc[common_dates]
        signals = signals.loc[common_dates]

        # Determine rebalance dates.
        rebalance_dates = self._rebalance_dates(common_dates)

        positions = self._build_positions(signals, rebalance_dates)
        returns, equity_curve = self._simulate_pnl(prices, positions)

        return self._summarize(
            prices.index,
            returns,
            equity_curve,
            positions,
        )

    def _rebalance_dates(self, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Select rebalance dates from the available date index."""
        # Use the last available date in each rebalance bucket.
        buckets = pd.Series(range(len(dates)), index=dates).resample(self.rebalance_freq).last()
        valid = buckets.dropna().astype(int)
        return dates[valid]

    def _build_positions(
        self,
        signals: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Construct an equal-weighted position matrix."""
        positions = pd.DataFrame(0.0, index=signals.index, columns=signals.columns)

        for i, date in enumerate(rebalance_dates):
            if date not in signals.index:
                continue
            row = signals.loc[date].dropna()
            if len(row) < self.top_n:
                continue

            top = row.nlargest(self.top_n)
            if self.mode == "long_only":
                weights = pd.Series(1.0 / len(top), index=top.index)
            else:  # long_short
                bottom = row.nsmallest(self.top_n)
                long_weights = pd.Series(0.5 / len(top), index=top.index)
                short_weights = pd.Series(-0.5 / len(bottom), index=bottom.index)
                weights = pd.concat([long_weights, short_weights])

            # Carry positions from this rebalance until the next one.
            if i + 1 < len(rebalance_dates):
                next_date = rebalance_dates[i + 1]
                mask = (positions.index >= date) & (positions.index < next_date)
            else:
                mask = positions.index >= date

            for ticker, weight in weights.items():
                if ticker in positions.columns:
                    positions.loc[mask, ticker] = weight

        return positions

    def _simulate_pnl(
        self,
        prices: pd.DataFrame,
        positions: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        """Compute period-by-period returns and equity curve."""
        # Forward-fill positions and align with next-day returns.
        aligned_positions = positions.shift(1).fillna(0.0)

        # Compute simple returns from prices.
        price_returns = prices.pct_change().fillna(0.0)

        # Portfolio return = sum of position weights * asset returns.
        gross_returns = (aligned_positions * price_returns).sum(axis=1)

        # Transaction costs: sum of absolute weight changes times cost.
        weight_changes = positions.diff().abs().sum(axis=1)
        costs = weight_changes * self.transaction_cost

        net_returns = gross_returns - costs
        net_returns = net_returns.dropna()

        equity_curve = (1.0 + net_returns).cumprod()
        return net_returns, equity_curve

    def _summarize(
        self,
        dates: pd.DatetimeIndex,
        returns: pd.Series,
        equity_curve: pd.Series,
        positions: pd.DataFrame,
    ) -> BacktestResult:
        """Compute summary statistics."""
        if returns.empty:
            raise ValueError("Backtest produced no returns.")

        total_return = equity_curve.iloc[-1] - 1.0
        n_years = len(returns) / 252.0
        annualized_return = (1.0 + total_return) ** (1.0 / max(n_years, 1e-6)) - 1.0
        annualized_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = (
            annualized_return / annualized_volatility
            if annualized_volatility > 0
            else 0.0
        )

        # Max drawdown from equity curve.
        peak = equity_curve.cummax()
        drawdown = (equity_curve - peak) / peak
        max_drawdown = drawdown.min()

        turnover = positions.diff().abs().sum(axis=1).mean()
        n_positions = (positions.abs() > 0).sum(axis=1).mean()

        return BacktestResult(
            start_date=dates[0],
            end_date=dates[-1],
            n_periods=len(returns),
            total_return=float(total_return),
            annualized_return=float(annualized_return),
            annualized_volatility=float(annualized_volatility),
            sharpe_ratio=float(sharpe_ratio),
            max_drawdown=float(max_drawdown),
            turnover_mean=float(turnover),
            n_positions_mean=float(n_positions),
            equity_curve=equity_curve,
            returns=returns,
            positions=positions,
        )


def generate_random_signals(
    prices: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate random cross-sectional signals for backtest demos.

    In production, signals come from model predictions. Random signals are
    useful for sanity-checking that the backtest machinery is neutral.
    """
    rng = np.random.default_rng(seed)
    signals = pd.DataFrame(
        rng.standard_normal(prices.shape),
        index=prices.index,
        columns=prices.columns,
    )
    return signals
