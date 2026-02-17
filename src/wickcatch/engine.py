"""Backtesting engine: iterates candles, manages trade entry and exit."""

import pandas as pd

from wickcatch.config import BacktestResult, StrategyConfig, TradeStatus
from wickcatch.indicators import add_indicators
from wickcatch.portfolio import Portfolio
from wickcatch.strategy import detect_signals


def run_backtest(df: pd.DataFrame, config: StrategyConfig) -> BacktestResult:
    """Run the wick catch backtest on OHLCV data.

    Args:
        df: DataFrame with OHLCV columns and DatetimeIndex.
        config: Strategy configuration.

    Returns:
        BacktestResult with trades, equity curve, and timestamps.
    """
    df = df.copy()
    add_indicators(df, atr_period=config.atr_period)
    signals = detect_signals(df, config)

    portfolio = Portfolio(config)

    for i in range(len(df)):
        row = df.iloc[i]
        ts = df.index[i]

        # --- Check exit conditions for open position ---
        if portfolio.has_position:
            trade = portfolio.current_trade
            trade.hold_candles += 1

            high = row["high"]
            low = row["low"]
            close = row["close"]
            open_price = row["open"]

            # Track excursions
            if high > trade._max_price:
                trade._max_price = high
            mfe = (trade._max_price - trade.entry_price) / trade.entry_price * 100
            mae = (trade.entry_price - low) / trade.entry_price * 100
            trade.max_favorable = max(trade.max_favorable, mfe)
            trade.max_adverse = max(trade.max_adverse, mae)

            # Update trailing stop if enabled
            if config.trailing_stop_pct > 0:
                new_trailing = trade._max_price * (1 - config.trailing_stop_pct / 100.0)
                if new_trailing > trade._trailing_sl:
                    trade._trailing_sl = new_trailing
                effective_sl = max(trade.stop_loss_price, trade._trailing_sl)
            else:
                effective_sl = trade.stop_loss_price

            sl_hit = low <= effective_sl
            tp_hit = high >= trade.take_profit_price

            if sl_hit and tp_hit:
                # Both hit in same candle: conservative assumption
                dist_to_sl = abs(open_price - effective_sl)
                dist_to_tp = abs(open_price - trade.take_profit_price)
                if dist_to_sl <= dist_to_tp:
                    portfolio.close_trade(ts, effective_sl, TradeStatus.CLOSED_SL)
                else:
                    portfolio.close_trade(ts, trade.take_profit_price, TradeStatus.CLOSED_TP)
            elif sl_hit:
                portfolio.close_trade(ts, effective_sl, TradeStatus.CLOSED_SL)
            elif tp_hit:
                portfolio.close_trade(ts, trade.take_profit_price, TradeStatus.CLOSED_TP)
            elif config.max_hold_candles > 0 and trade.hold_candles >= config.max_hold_candles:
                portfolio.close_trade(ts, close, TradeStatus.CLOSED_TIME)

        # --- Check entry conditions ---
        if not portfolio.has_position and not portfolio.cooldown_active and signals.iloc[i]:
            if config.entry_mode == "close":
                entry_price = row["close"]
                portfolio.open_trade(ts, entry_price)
            elif config.entry_mode == "wick_midpoint":
                # Place limit order at midpoint of lower wick
                limit_price = (row["body_bottom"] + row["low"]) / 2
                # Check if next candle fills the limit order
                if i + 1 < len(df):
                    next_low = df.iloc[i + 1]["low"]
                    if next_low <= limit_price:
                        next_ts = df.index[i + 1]
                        portfolio.open_trade(next_ts, limit_price)

        portfolio.tick_cooldown()
        portfolio.record_equity(ts, row["close"])

    # Force-close any remaining position at the last close price
    if portfolio.has_position:
        last_row = df.iloc[-1]
        portfolio.close_trade(df.index[-1], last_row["close"], TradeStatus.CLOSED_TIME)

    return BacktestResult(
        trades=portfolio.trades,
        equity_curve=portfolio.equity_curve,
        timestamps=portfolio.timestamps,
        config=config,
    )
