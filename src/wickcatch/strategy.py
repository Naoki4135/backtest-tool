"""Wick catch signal detection logic."""

import pandas as pd

from wickcatch.config import StrategyConfig


def detect_signals(df: pd.DataFrame, config: StrategyConfig) -> pd.Series:
    """Detect wick catch entry signals using multi-filter approach.

    All enabled filters are applied with AND logic. A candle must pass
    every active filter to generate a signal.

    Filters:
        1. Wick ratio: lower wick >= threshold fraction of candle range
        2. ATR filter: lower wick >= ATR * multiplier
        3. Percentage filter: lower wick >= min_pct% of close price
        4. Volume filter: volume >= multiplier * average volume
        5. Close position: close must be in upper half of candle range
        6. Lower wick dominance: lower wick > upper wick

    Args:
        df: DataFrame with OHLCV + indicator columns (from add_indicators).
        config: Strategy configuration with filter thresholds.

    Returns:
        Boolean Series where True indicates an entry signal.
    """
    signals = pd.Series(True, index=df.index)

    # Filter 1: Lower wick ratio threshold
    signals &= df["wick_ratio"] >= config.wick_ratio_threshold

    # Filter 2: ATR-based wick size filter
    if config.use_atr_filter:
        signals &= df["lower_wick"] >= (df["atr"] * config.wick_atr_multiplier)

    # Filter 3: Minimum percentage filter
    if config.use_pct_filter:
        min_wick_abs = df["close"] * (config.min_wick_pct / 100.0)
        signals &= df["lower_wick"] >= min_wick_abs

    # Filter 4: Volume confirmation
    if config.volume_filter_multiplier > 0:
        signals &= df["volume"] >= (df["avg_volume"] * config.volume_filter_multiplier)

    # Filter 5: Close in upper half of candle range (recovery confirmation)
    range_midpoint = df["low"] + df["candle_range"] / 2
    signals &= df["close"] >= range_midpoint

    # Filter 6: Lower wick must dominate upper wick
    signals &= df["lower_wick"] > df["upper_wick"]

    signals = signals.fillna(False)
    return signals
