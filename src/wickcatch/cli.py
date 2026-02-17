"""Command-line interface for the wick catch backtesting tool."""

import argparse
import sys

from wickcatch.config import StrategyConfig
from wickcatch.data import fetch_ohlcv
from wickcatch.engine import run_backtest
from wickcatch.metrics import compute_metrics, format_metrics
from wickcatch.visualization import generate_charts


def parse_args(argv: list[str] | None = None) -> StrategyConfig:
    """Parse CLI arguments into a StrategyConfig."""
    parser = argparse.ArgumentParser(
        prog="wickcatch",
        description="Backtest a cryptocurrency wick catch trading strategy.",
    )

    # Data options
    data_group = parser.add_argument_group("Data options")
    data_group.add_argument(
        "--symbol", default="BTC/USDT", help="Trading pair (default: BTC/USDT)"
    )
    data_group.add_argument(
        "--timeframe",
        default="5m",
        choices=["1m", "3m", "5m", "15m", "30m", "1h"],
        help="Candle interval (default: 5m)",
    )
    data_group.add_argument(
        "--start", default="2025-01-01", help="Start date YYYY-MM-DD (default: 2025-01-01)"
    )
    data_group.add_argument(
        "--end", default="2025-12-31", help="End date YYYY-MM-DD (default: 2025-12-31)"
    )

    # Detection options
    detect_group = parser.add_argument_group("Detection options")
    detect_group.add_argument(
        "--wick-ratio",
        type=float,
        default=0.65,
        help="Min lower wick ratio of candle range (default: 0.65)",
    )
    detect_group.add_argument(
        "--wick-atr-mult",
        type=float,
        default=1.5,
        help="ATR multiplier for wick size filter (default: 1.5)",
    )
    detect_group.add_argument(
        "--min-wick-pct",
        type=float,
        default=0.5,
        help="Min wick as %% of close price (default: 0.5)",
    )
    detect_group.add_argument(
        "--atr-period",
        type=int,
        default=14,
        help="ATR lookback period (default: 14)",
    )
    detect_group.add_argument(
        "--no-atr-filter",
        action="store_true",
        help="Disable ATR-based wick filter",
    )
    detect_group.add_argument(
        "--no-pct-filter",
        action="store_true",
        help="Disable percentage-based wick filter",
    )
    detect_group.add_argument(
        "--volume-mult",
        type=float,
        default=1.2,
        help="Volume filter multiplier, 0=disabled (default: 1.2)",
    )

    # Trade options
    trade_group = parser.add_argument_group("Trade options")
    trade_group.add_argument(
        "--entry-mode",
        default="close",
        choices=["close", "wick_midpoint"],
        help="Entry price mode (default: close)",
    )
    trade_group.add_argument(
        "--tp", type=float, default=1.0, help="Take-profit %% (default: 1.0)"
    )
    trade_group.add_argument(
        "--sl", type=float, default=0.5, help="Stop-loss %% (default: 0.5)"
    )
    trade_group.add_argument(
        "--trailing-stop",
        type=float,
        default=0.0,
        help="Trailing stop %%, 0=disabled (default: 0)",
    )
    trade_group.add_argument(
        "--max-hold",
        type=int,
        default=0,
        help="Max candles to hold, 0=unlimited (default: 0)",
    )
    trade_group.add_argument(
        "--cooldown",
        type=int,
        default=3,
        help="Candles between trades (default: 3)",
    )

    # Portfolio options
    portfolio_group = parser.add_argument_group("Portfolio options")
    portfolio_group.add_argument(
        "--capital",
        type=float,
        default=10000.0,
        help="Initial capital in USDT (default: 10000)",
    )
    portfolio_group.add_argument(
        "--position-size",
        type=float,
        default=100.0,
        help="Position size as %% of capital (default: 100)",
    )
    portfolio_group.add_argument(
        "--fee", type=float, default=0.075, help="Fee %% per side (default: 0.075)"
    )
    portfolio_group.add_argument(
        "--allow-pyramiding",
        action="store_true",
        help="Allow multiple concurrent positions",
    )

    # Output options
    output_group = parser.add_argument_group("Output options")
    output_group.add_argument(
        "--output-dir", default="output", help="Directory for output files (default: output)"
    )
    output_group.add_argument(
        "--no-charts", action="store_true", help="Skip chart generation"
    )
    output_group.add_argument(
        "--no-cache", action="store_true", help="Force fresh data fetch"
    )
    output_group.add_argument(
        "--verbose", action="store_true", help="Print per-trade details"
    )

    args = parser.parse_args(argv)

    return StrategyConfig(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start_date=args.start,
        end_date=args.end,
        wick_ratio_threshold=args.wick_ratio,
        wick_atr_multiplier=args.wick_atr_mult,
        min_wick_pct=args.min_wick_pct,
        atr_period=args.atr_period,
        use_atr_filter=not args.no_atr_filter,
        use_pct_filter=not args.no_pct_filter,
        volume_filter_multiplier=args.volume_mult,
        entry_mode=args.entry_mode,
        take_profit_pct=args.tp,
        stop_loss_pct=args.sl,
        trailing_stop_pct=args.trailing_stop,
        max_hold_candles=args.max_hold,
        cooldown_candles=args.cooldown,
        initial_capital=args.capital,
        position_size_pct=args.position_size,
        fee_pct=args.fee,
        allow_pyramiding=args.allow_pyramiding,
        output_dir=args.output_dir,
        save_charts=not args.no_charts,
        verbose=args.verbose,
    )


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the wick catch backtest CLI."""
    config = parse_args(argv)

    # Fetch data
    df = fetch_ohlcv(
        symbol=config.symbol,
        timeframe=config.timeframe,
        start_date=config.start_date,
        end_date=config.end_date,
        use_cache=not config.verbose or True,
    )
    print(f"Data: {len(df)} candles loaded.\n")

    # Run backtest
    print("Running backtest...")
    result = run_backtest(df, config)

    # Compute metrics
    metrics = compute_metrics(result)

    # Print summary
    print()
    print(format_metrics(metrics, config))

    # Print per-trade details if verbose
    if config.verbose and result.trades:
        print("\n--- TRADE LOG ---")
        for i, t in enumerate(result.trades, 1):
            direction = "WIN" if t.pnl > 0 else "LOSS"
            print(
                f"  #{i:3d} | {t.entry_time} | "
                f"Entry: ${t.entry_price:,.2f} | "
                f"Exit: ${t.exit_price:,.2f} | "
                f"PnL: {'+' if t.pnl >= 0 else ''}${t.pnl:,.2f} "
                f"({'+' if t.pnl_pct >= 0 else ''}{t.pnl_pct:.2f}%) | "
                f"{t.status.value} | {direction} | "
                f"Hold: {t.hold_candles} candles"
            )
        print()

    # Generate charts
    if config.save_charts:
        print("Generating charts...")
        saved = generate_charts(result)
        for path in saved:
            print(f"  Saved: {path}")
        print()


if __name__ == "__main__":
    main()
