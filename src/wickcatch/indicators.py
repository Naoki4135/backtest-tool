"""Technical indicator calculations for wick catch strategy."""

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range using Wilder's smoothing (RMA).

    Args:
        df: DataFrame with columns [high, low, close].
        period: ATR lookback period.

    Returns:
        Series of ATR values.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Wilder's smoothing (RMA)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def compute_wick_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add wick geometry columns to the DataFrame.

    Adds columns: body_top, body_bottom, candle_range, lower_wick,
    upper_wick, body_size, wick_ratio.

    Args:
        df: DataFrame with columns [open, high, low, close].

    Returns:
        The same DataFrame with added columns (modified in place).
    """
    df["body_top"] = df[["open", "close"]].max(axis=1)
    df["body_bottom"] = df[["open", "close"]].min(axis=1)
    df["candle_range"] = df["high"] - df["low"]
    df["lower_wick"] = df["body_bottom"] - df["low"]
    df["upper_wick"] = df["high"] - df["body_top"]
    df["body_size"] = df["body_top"] - df["body_bottom"]
    df["wick_ratio"] = df["lower_wick"] / df["candle_range"].replace(0, np.nan)

    return df


def add_indicators(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """Compute and add all indicators needed for the strategy.

    Args:
        df: DataFrame with OHLCV columns.
        atr_period: ATR lookback period.

    Returns:
        DataFrame with indicator columns added.
    """
    df["atr"] = compute_atr(df, period=atr_period)
    compute_wick_features(df)
    df["avg_volume"] = df["volume"].rolling(window=20, min_periods=1).mean()
    return df
