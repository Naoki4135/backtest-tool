"""Tests for indicators module."""

import numpy as np
import pandas as pd
import pytest

from wickcatch.indicators import compute_atr, compute_wick_features, add_indicators


def _make_ohlcv(rows: list[tuple]) -> pd.DataFrame:
    """Create a small OHLCV DataFrame from tuples of (open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    df.index = pd.date_range("2025-01-01", periods=len(rows), freq="5min", tz="UTC")
    df.index.name = "timestamp"
    return df


class TestComputeWickFeatures:
    def test_basic_wick_geometry(self):
        # Hammer candle: open=100, high=101, low=95, close=100.5
        df = _make_ohlcv([(100, 101, 95, 100.5, 1000)])
        compute_wick_features(df)

        assert df["body_top"].iloc[0] == 100.5
        assert df["body_bottom"].iloc[0] == 100.0
        assert df["candle_range"].iloc[0] == 6.0  # 101 - 95
        assert df["lower_wick"].iloc[0] == 5.0    # 100 - 95
        assert df["upper_wick"].iloc[0] == 0.5     # 101 - 100.5
        assert df["body_size"].iloc[0] == 0.5      # 100.5 - 100
        assert abs(df["wick_ratio"].iloc[0] - 5.0 / 6.0) < 1e-10

    def test_zero_range_candle(self):
        # Doji with no range
        df = _make_ohlcv([(100, 100, 100, 100, 500)])
        compute_wick_features(df)

        assert df["candle_range"].iloc[0] == 0
        assert np.isnan(df["wick_ratio"].iloc[0])


class TestComputeATR:
    def test_atr_returns_series(self):
        rows = [(100, 102, 98, 101, 1000)] * 20
        df = _make_ohlcv(rows)
        atr = compute_atr(df, period=14)

        assert isinstance(atr, pd.Series)
        assert len(atr) == len(df)
        # ATR of constant candles should converge to the true range (4.0)
        assert abs(atr.iloc[-1] - 4.0) < 0.5


class TestAddIndicators:
    def test_adds_all_columns(self):
        rows = [(100, 105, 95, 102, 1000)] * 20
        df = _make_ohlcv(rows)
        add_indicators(df, atr_period=14)

        expected_cols = [
            "atr", "body_top", "body_bottom", "candle_range",
            "lower_wick", "upper_wick", "body_size", "wick_ratio", "avg_volume",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"
