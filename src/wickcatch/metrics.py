"""Performance metrics calculation for backtest results."""

import math

import numpy as np

from wickcatch.config import BacktestResult, TradeStatus


def compute_metrics(result: BacktestResult) -> dict:
    """Compute performance metrics from backtest results.

    Args:
        result: BacktestResult with trades and equity curve.

    Returns:
        Dictionary of computed metrics.
    """
    trades = result.trades
    config = result.config
    equity = result.equity_curve

    metrics: dict = {}

    # Basic counts
    metrics["total_trades"] = len(trades)
    if not trades:
        metrics["win_rate"] = 0.0
        metrics["total_pnl"] = 0.0
        metrics["total_pnl_pct"] = 0.0
        metrics["avg_pnl"] = 0.0
        metrics["avg_win"] = 0.0
        metrics["avg_loss"] = 0.0
        metrics["profit_factor"] = 0.0
        metrics["max_drawdown_pct"] = _compute_max_drawdown(equity)
        metrics["sharpe_ratio"] = 0.0
        metrics["max_consecutive_losses"] = 0
        metrics["wins"] = 0
        metrics["losses"] = 0
        metrics["tp_exits"] = 0
        metrics["sl_exits"] = 0
        metrics["time_exits"] = 0
        return metrics

    pnls = [t.pnl for t in trades]
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]

    metrics["wins"] = len(wins)
    metrics["losses"] = len(losses)
    metrics["win_rate"] = len(wins) / len(trades) * 100.0

    # PnL
    metrics["total_pnl"] = sum(pnls)
    metrics["total_pnl_pct"] = metrics["total_pnl"] / config.initial_capital * 100.0
    metrics["avg_pnl"] = np.mean(pnls)
    metrics["avg_win"] = np.mean([t.pnl for t in wins]) if wins else 0.0
    metrics["avg_loss"] = np.mean([t.pnl for t in losses]) if losses else 0.0

    # Profit factor
    gross_profit = sum(t.pnl for t in wins)
    gross_loss = abs(sum(t.pnl for t in losses))
    metrics["profit_factor"] = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Max drawdown
    metrics["max_drawdown_pct"] = _compute_max_drawdown(equity)

    # Sharpe ratio (annualized, assuming candle-level returns)
    if len(equity) > 1:
        returns = np.diff(equity) / equity[:-1]
        if np.std(returns) > 0:
            # Estimate annualization factor from timeframe
            timeframe = config.timeframe
            candles_per_year = _candles_per_year(timeframe)
            metrics["sharpe_ratio"] = (
                np.mean(returns) / np.std(returns) * math.sqrt(candles_per_year)
            )
        else:
            metrics["sharpe_ratio"] = 0.0
    else:
        metrics["sharpe_ratio"] = 0.0

    # Max consecutive losses
    max_consec = 0
    current_consec = 0
    for t in trades:
        if t.pnl <= 0:
            current_consec += 1
            max_consec = max(max_consec, current_consec)
        else:
            current_consec = 0
    metrics["max_consecutive_losses"] = max_consec

    # Exit breakdown
    metrics["tp_exits"] = sum(1 for t in trades if t.status == TradeStatus.CLOSED_TP)
    metrics["sl_exits"] = sum(1 for t in trades if t.status == TradeStatus.CLOSED_SL)
    metrics["time_exits"] = sum(1 for t in trades if t.status == TradeStatus.CLOSED_TIME)

    result.metrics = metrics
    return metrics


def format_metrics(metrics: dict, config) -> str:
    """Format metrics as a human-readable summary string."""
    lines = [
        "=" * 72,
        "                WICK CATCH BACKTEST RESULTS",
        "=" * 72,
        f"Symbol:              {config.symbol}",
        f"Timeframe:           {config.timeframe}",
        f"Period:              {config.start_date} to {config.end_date}",
        "",
        "--- DETECTION PARAMETERS ---",
        f"Wick ratio threshold:  >= {config.wick_ratio_threshold * 100:.1f}%",
        f"ATR multiplier:        >= {config.wick_atr_multiplier}x ATR({config.atr_period})"
        if config.use_atr_filter
        else "ATR filter:            Disabled",
        f"Min wick percentage:   >= {config.min_wick_pct:.2f}%"
        if config.use_pct_filter
        else "Pct filter:            Disabled",
        f"Volume filter:         >= {config.volume_filter_multiplier}x avg"
        if config.volume_filter_multiplier > 0
        else "Volume filter:         Disabled",
        "",
        "--- TRADE PARAMETERS ---",
        f"Entry mode:          {config.entry_mode}",
        f"Take profit:         {config.take_profit_pct:.2f}%",
        f"Stop loss:           {config.stop_loss_pct:.2f}%",
        f"Trailing stop:       {config.trailing_stop_pct:.2f}%"
        if config.trailing_stop_pct > 0
        else "Trailing stop:       Disabled",
        f"Max hold:            {config.max_hold_candles} candles"
        if config.max_hold_candles > 0
        else "Max hold:            Unlimited",
        f"Cooldown:            {config.cooldown_candles} candles",
        f"Fee:                 {config.fee_pct:.3f}% per side",
        f"Initial capital:     ${config.initial_capital:,.2f}",
        "",
        "--- PERFORMANCE ---",
        f"Total trades:        {metrics['total_trades']}",
        f"Win rate:            {metrics['win_rate']:.2f}%  "
        f"({metrics['wins']} wins / {metrics['losses']} losses)",
        f"Total PnL:           {'+' if metrics['total_pnl'] >= 0 else ''}"
        f"${metrics['total_pnl']:,.2f}  "
        f"({'+' if metrics['total_pnl_pct'] >= 0 else ''}"
        f"{metrics['total_pnl_pct']:.2f}%)",
        f"Avg profit/trade:    ${metrics['avg_pnl']:,.2f}",
        f"Avg win:             ${metrics['avg_win']:,.2f}",
        f"Avg loss:            ${metrics['avg_loss']:,.2f}",
        f"Profit factor:       {metrics['profit_factor']:.2f}",
        f"Max drawdown:        -{metrics['max_drawdown_pct']:.2f}%",
        f"Max consecutive L:   {metrics['max_consecutive_losses']}",
        f"Sharpe ratio:        {metrics['sharpe_ratio']:.2f} (annualized)",
        "",
        "--- EXIT BREAKDOWN ---",
        f"Take profit hits:    {metrics['tp_exits']}",
        f"Stop loss hits:      {metrics['sl_exits']}",
        f"Time exits:          {metrics['time_exits']}",
        "=" * 72,
    ]
    return "\n".join(lines)


def _compute_max_drawdown(equity: list[float]) -> float:
    """Compute maximum drawdown percentage from equity curve."""
    if not equity:
        return 0.0
    peak = equity[0]
    max_dd = 0.0
    for e in equity:
        if e > peak:
            peak = e
        dd = (peak - e) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    return max_dd


def _candles_per_year(timeframe: str) -> float:
    """Estimate the number of candles in a year for annualization."""
    minutes_map = {
        "1m": 1,
        "3m": 3,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "2h": 120,
        "4h": 240,
        "1d": 1440,
    }
    minutes = minutes_map.get(timeframe, 5)
    # Crypto markets run 24/7/365
    return 365 * 24 * 60 / minutes
