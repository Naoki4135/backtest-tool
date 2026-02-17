"""Tests for metrics module."""

from datetime import datetime, timezone

from wickcatch.config import BacktestResult, StrategyConfig, Trade, TradeStatus
from wickcatch.metrics import compute_metrics


def _make_trade(pnl: float, pnl_pct: float, status: TradeStatus) -> Trade:
    return Trade(
        entry_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
        entry_price=100.0,
        position_size=1.0,
        position_value=100.0,
        stop_loss_price=99.5,
        take_profit_price=101.0,
        exit_time=datetime(2025, 1, 1, 1, 0, tzinfo=timezone.utc),
        exit_price=101.0 if pnl > 0 else 99.5,
        status=status,
        pnl=pnl,
        pnl_pct=pnl_pct,
        fees_paid=0.15,
    )


class TestComputeMetrics:
    def test_empty_trades(self):
        config = StrategyConfig()
        result = BacktestResult(
            trades=[], equity_curve=[10000.0], timestamps=[datetime.now()], config=config
        )
        metrics = compute_metrics(result)

        assert metrics["total_trades"] == 0
        assert metrics["win_rate"] == 0.0
        assert metrics["total_pnl"] == 0.0

    def test_all_wins(self):
        config = StrategyConfig(initial_capital=10000)
        trades = [
            _make_trade(100.0, 1.0, TradeStatus.CLOSED_TP),
            _make_trade(50.0, 0.5, TradeStatus.CLOSED_TP),
        ]
        result = BacktestResult(
            trades=trades,
            equity_curve=[10000, 10100, 10150],
            timestamps=[datetime(2025, 1, 1), datetime(2025, 1, 2), datetime(2025, 1, 3)],
            config=config,
        )
        metrics = compute_metrics(result)

        assert metrics["total_trades"] == 2
        assert metrics["win_rate"] == 100.0
        assert metrics["total_pnl"] == 150.0
        assert metrics["tp_exits"] == 2
        assert metrics["sl_exits"] == 0

    def test_mixed_wins_losses(self):
        config = StrategyConfig(initial_capital=10000)
        trades = [
            _make_trade(100.0, 1.0, TradeStatus.CLOSED_TP),
            _make_trade(-50.0, -0.5, TradeStatus.CLOSED_SL),
            _make_trade(80.0, 0.8, TradeStatus.CLOSED_TP),
        ]
        result = BacktestResult(
            trades=trades,
            equity_curve=[10000, 10100, 10050, 10130],
            timestamps=[
                datetime(2025, 1, 1),
                datetime(2025, 1, 2),
                datetime(2025, 1, 3),
                datetime(2025, 1, 4),
            ],
            config=config,
        )
        metrics = compute_metrics(result)

        assert metrics["total_trades"] == 3
        assert metrics["wins"] == 2
        assert metrics["losses"] == 1
        assert abs(metrics["win_rate"] - 66.67) < 0.1
        assert metrics["total_pnl"] == 130.0
        assert metrics["profit_factor"] == (100.0 + 80.0) / 50.0
        assert metrics["max_consecutive_losses"] == 1

    def test_max_drawdown(self):
        config = StrategyConfig(initial_capital=10000)
        result = BacktestResult(
            trades=[],
            equity_curve=[10000, 10500, 9500, 10200],
            timestamps=[
                datetime(2025, 1, 1),
                datetime(2025, 1, 2),
                datetime(2025, 1, 3),
                datetime(2025, 1, 4),
            ],
            config=config,
        )
        metrics = compute_metrics(result)

        # Peak is 10500, trough is 9500, DD = (10500-9500)/10500 = 9.52%
        assert abs(metrics["max_drawdown_pct"] - 9.52) < 0.1
