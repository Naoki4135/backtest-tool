"""Tests for strategy module."""

import pandas as pd

from wickcatch.config import StrategyConfig
from wickcatch.indicators import add_indicators
from wickcatch.strategy import detect_signals


def _make_ohlcv(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    df.index = pd.date_range("2025-01-01", periods=len(rows), freq="5min", tz="UTC")
    df.index.name = "timestamp"
    return df


class TestDetectSignals:
    def test_strong_hammer_generates_signal(self):
        """A strong hammer candle should generate a signal."""
        # Build enough history for ATR, then add a strong hammer
        normal = [(100, 101, 99, 100, 1000)] * 20
        # Hammer: open=100, high=100.5, low=94, close=100.3
        # lower_wick = 100 - 94 = 6.0, range = 100.5 - 94 = 6.5
        # wick_ratio = 6.0/6.5 = 0.923
        hammer = [(100, 100.5, 94, 100.3, 1500)]
        df = _make_ohlcv(normal + hammer)
        add_indicators(df, atr_period=14)

        config = StrategyConfig(
            wick_ratio_threshold=0.65,
            wick_atr_multiplier=1.5,
            min_wick_pct=0.5,
            volume_filter_multiplier=1.2,
        )
        signals = detect_signals(df, config)

        # The hammer candle (last one) should be a signal
        assert signals.iloc[-1] is True or signals.iloc[-1] == True

    def test_no_signal_on_normal_candle(self):
        """Normal small candles should not generate signals."""
        rows = [(100, 101, 99, 100.5, 1000)] * 25
        df = _make_ohlcv(rows)
        add_indicators(df, atr_period=14)

        config = StrategyConfig()
        signals = detect_signals(df, config)

        assert not signals.any()

    def test_no_signal_when_close_in_lower_half(self):
        """A candle closing in the lower half should not generate a signal."""
        normal = [(100, 101, 99, 100, 1000)] * 20
        # Big wick but close near the low
        bad_candle = [(100, 100.5, 90, 93, 1500)]
        df = _make_ohlcv(normal + bad_candle)
        add_indicators(df, atr_period=14)

        config = StrategyConfig(volume_filter_multiplier=0)
        signals = detect_signals(df, config)

        assert not signals.iloc[-1]
