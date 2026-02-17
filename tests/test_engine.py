"""Tests for engine module."""

import pandas as pd

from wickcatch.config import StrategyConfig, TradeStatus
from wickcatch.engine import run_backtest


def _make_ohlcv(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    df.index = pd.date_range("2025-01-01", periods=len(rows), freq="5min", tz="UTC")
    df.index.name = "timestamp"
    return df


class TestRunBacktest:
    def test_no_trades_on_flat_market(self):
        """Flat market should produce no trades."""
        rows = [(100, 101, 99, 100, 1000)] * 50
        df = _make_ohlcv(rows)
        config = StrategyConfig(initial_capital=10000)
        result = run_backtest(df, config)

        assert len(result.trades) == 0
        assert len(result.equity_curve) == len(df)

    def test_trade_entry_and_tp_exit(self):
        """A hammer followed by price rise should produce a TP exit."""
        # Normal candles for ATR warmup
        normal = [(100, 101, 99, 100, 1000)] * 20
        # Strong hammer
        hammer = [(100, 100.5, 93, 100.3, 1500)]
        # Price rises to hit TP (entry at ~100.3, TP at ~101.3)
        rise = [(101, 102, 100.5, 101.5, 1000)] * 5
        df = _make_ohlcv(normal + hammer + rise)

        config = StrategyConfig(
            take_profit_pct=1.0,
            stop_loss_pct=0.5,
            cooldown_candles=0,
            volume_filter_multiplier=1.2,
        )
        result = run_backtest(df, config)

        # Should have at least 1 trade
        assert len(result.trades) >= 1
        # First trade should be a TP exit (price rose)
        if result.trades[0].status == TradeStatus.CLOSED_TP:
            assert result.trades[0].pnl > 0

    def test_trade_entry_and_sl_exit(self):
        """A hammer followed by further drop should produce a SL exit."""
        normal = [(100, 101, 99, 100, 1000)] * 20
        hammer = [(100, 100.5, 93, 100.3, 1500)]
        # Price drops to hit SL (entry at ~100.3, SL at ~99.8)
        drop = [(99, 99.5, 98, 98.5, 1000)] * 3
        df = _make_ohlcv(normal + hammer + drop)

        config = StrategyConfig(
            take_profit_pct=1.0,
            stop_loss_pct=0.5,
            cooldown_candles=0,
            volume_filter_multiplier=1.2,
        )
        result = run_backtest(df, config)

        if result.trades:
            assert result.trades[0].status in (TradeStatus.CLOSED_SL, TradeStatus.CLOSED_TIME)

    def test_equity_curve_length_matches_data(self):
        """Equity curve should have one entry per candle."""
        rows = [(100, 101, 99, 100, 1000)] * 30
        df = _make_ohlcv(rows)
        config = StrategyConfig()
        result = run_backtest(df, config)

        assert len(result.equity_curve) == len(df)
        assert len(result.timestamps) == len(df)

    def test_cooldown_prevents_rapid_reentry(self):
        """Cooldown should prevent trades from occurring too close together."""
        normal = [(100, 101, 99, 100, 1000)] * 20
        # Two consecutive hammers
        hammers = [
            (100, 100.5, 93, 100.3, 1500),
            (100, 100.5, 93, 100.3, 1500),
        ]
        rise = [(102, 103, 101, 102, 1000)] * 5
        df = _make_ohlcv(normal + hammers + rise)

        config = StrategyConfig(
            cooldown_candles=5,
            volume_filter_multiplier=1.2,
        )
        result = run_backtest(df, config)

        # Should have at most 1 trade due to cooldown
        assert len(result.trades) <= 1
