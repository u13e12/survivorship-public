"""Point-in-time feature engineering patterns.

All functions are stateless and operate on Series aligned to a single ticker.
They assume the caller has already handled split-adjustment and staleness
validation upstream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_returns(prices: pd.Series, window: int) -> pd.Series:
    """Point-in-time log return over ``window`` bars."""
    ratio = prices / prices.shift(window)
    return np.log(ratio.replace([np.inf, -np.inf], np.nan))


def rolling_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Rolling annualized volatility of returns."""
    return returns.rolling(window).std() * np.sqrt(252)


def relative_volume(volume: pd.Series, window: int) -> pd.Series:
    """Today's volume versus the rolling median volume."""
    median_volume = volume.rolling(window).median()
    return volume / median_volume


def momentum_score(prices: pd.Series, short_window: int, long_window: int) -> pd.Series:
    """Simple momentum as the difference between short and long horizon log returns."""
    short_ret = rolling_returns(prices, short_window)
    long_ret = rolling_returns(prices, long_window)
    return short_ret - long_ret


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Relative strength index, a bounded momentum oscillator."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss
    rsi_value = 100.0 - (100.0 / (1.0 + rs))
    return rsi_value


def point_in_time_feature_frame(
    prices: pd.Series,
    volume: pd.Series,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Build a small point-in-time feature frame for demonstration.

    Real feature catalogs are larger and validated against staleness, corporate
    actions, and source-specific schemas.
    """
    windows = windows or [5, 10, 20]
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan)

    features: dict[str, pd.Series] = {}
    for w in windows:
        features[f"return_{w}d"] = rolling_returns(prices, w)
        features[f"volatility_{w}d"] = rolling_volatility(returns, w)
        features[f"relative_volume_{w}d"] = relative_volume(volume, w)

    features["momentum_10_50"] = momentum_score(prices, 10, 50)
    features["rsi_14"] = rsi(prices, 14)

    return pd.DataFrame(features)
