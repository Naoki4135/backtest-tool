"""Chart generation for backtest results."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

from wickcatch.config import BacktestResult, TradeStatus


def generate_charts(result: BacktestResult) -> list[str]:
    """Generate all charts and save as PNG files.

    Args:
        result: BacktestResult with trades, equity curve, and metrics.

    Returns:
        List of saved file paths.
    """
    os.makedirs(result.config.output_dir, exist_ok=True)
    plt.style.use("dark_background")

    saved: list[str] = []

    path = _plot_equity_curve(result)
    saved.append(path)

    path = _plot_price_with_trades(result)
    saved.append(path)

    if result.trades:
        path = _plot_pnl_distribution(result)
        saved.append(path)

        path = _plot_cumulative_pnl(result)
        saved.append(path)

    plt.close("all")
    return saved


def _plot_equity_curve(result: BacktestResult) -> str:
    """Plot equity curve with drawdown shading."""
    fig, ax = plt.subplots(figsize=(14, 6))

    timestamps = result.timestamps
    equity = np.array(result.equity_curve)

    ax.plot(timestamps, equity, color="#00d4aa", linewidth=1.2, label="Equity")

    # Drawdown shading
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    ax2 = ax.twinx()
    ax2.fill_between(
        timestamps, 0, -drawdown, alpha=0.3, color="#ff4444", label="Drawdown"
    )
    ax2.set_ylabel("Drawdown (%)", color="#ff4444")
    ax2.set_ylim(-max(drawdown.max() * 1.5, 1), 0)
    ax2.tick_params(axis="y", colors="#ff4444")

    # Reference line at initial capital
    ax.axhline(
        result.config.initial_capital,
        color="gray",
        linestyle="--",
        alpha=0.5,
        label=f"Initial: ${result.config.initial_capital:,.0f}",
    )

    metrics = result.metrics
    title = (
        f"Equity Curve | "
        f"PnL: {'+' if metrics.get('total_pnl_pct', 0) >= 0 else ''}"
        f"{metrics.get('total_pnl_pct', 0):.2f}% | "
        f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f} | "
        f"Max DD: -{metrics.get('max_drawdown_pct', 0):.2f}%"
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (USDT)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()

    path = os.path.join(result.config.output_dir, "equity_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def _plot_price_with_trades(result: BacktestResult) -> str:
    """Plot price chart with entry/exit markers."""
    fig, ax = plt.subplots(figsize=(14, 6))

    timestamps = result.timestamps
    equity = result.equity_curve

    # We need price data, but we only have equity/timestamps
    # Plot entries and exits on equity curve as proxy
    # Actually, let's plot entry/exit prices
    entry_times = []
    entry_prices = []
    tp_times = []
    tp_prices = []
    sl_times = []
    sl_prices = []
    time_times = []
    time_prices = []

    for trade in result.trades:
        entry_times.append(trade.entry_time)
        entry_prices.append(trade.entry_price)
        if trade.exit_time and trade.exit_price:
            if trade.status == TradeStatus.CLOSED_TP:
                tp_times.append(trade.exit_time)
                tp_prices.append(trade.exit_price)
            elif trade.status == TradeStatus.CLOSED_SL:
                sl_times.append(trade.exit_time)
                sl_prices.append(trade.exit_price)
            else:
                time_times.append(trade.exit_time)
                time_prices.append(trade.exit_price)

    # Plot trade price points connected by lines
    for trade in result.trades:
        if trade.exit_time and trade.exit_price:
            color = "#00d4aa" if trade.pnl > 0 else "#ff4444"
            ax.plot(
                [trade.entry_time, trade.exit_time],
                [trade.entry_price, trade.exit_price],
                color=color,
                alpha=0.3,
                linewidth=0.8,
            )

    if entry_times:
        ax.scatter(
            entry_times, entry_prices,
            marker="^", color="#00d4aa", s=50, zorder=5, label="Entry"
        )
    if tp_times:
        ax.scatter(
            tp_times, tp_prices,
            marker="v", color="#4488ff", s=50, zorder=5, label="TP Exit"
        )
    if sl_times:
        ax.scatter(
            sl_times, sl_prices,
            marker="v", color="#ff4444", s=50, zorder=5, label="SL Exit"
        )
    if time_times:
        ax.scatter(
            time_times, time_prices,
            marker="x", color="#ffaa00", s=50, zorder=5, label="Time Exit"
        )

    ax.set_title(
        f"Trades | {result.config.symbol} {result.config.timeframe} | "
        f"{len(result.trades)} trades",
        fontsize=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Price (USDT)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()

    path = os.path.join(result.config.output_dir, "price_with_trades.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def _plot_pnl_distribution(result: BacktestResult) -> str:
    """Plot histogram of per-trade PnL percentages."""
    fig, ax = plt.subplots(figsize=(10, 5))

    pnl_pcts = [t.pnl_pct for t in result.trades]
    pos = [p for p in pnl_pcts if p > 0]
    neg = [p for p in pnl_pcts if p <= 0]

    bins = np.linspace(min(pnl_pcts), max(pnl_pcts), 30)

    if pos:
        ax.hist(pos, bins=bins, color="#00d4aa", alpha=0.7, label="Wins")
    if neg:
        ax.hist(neg, bins=bins, color="#ff4444", alpha=0.7, label="Losses")

    ax.axvline(0, color="white", linestyle="--", alpha=0.5)

    mean_pnl = np.mean(pnl_pcts)
    median_pnl = np.median(pnl_pcts)
    ax.axvline(mean_pnl, color="#ffaa00", linestyle="-", alpha=0.7, label=f"Mean: {mean_pnl:.2f}%")
    ax.axvline(
        median_pnl, color="#aa88ff", linestyle="-", alpha=0.7, label=f"Median: {median_pnl:.2f}%"
    )

    ax.set_title("Per-Trade PnL Distribution", fontsize=12)
    ax.set_xlabel("PnL (%)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()

    path = os.path.join(result.config.output_dir, "pnl_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def _plot_cumulative_pnl(result: BacktestResult) -> str:
    """Plot cumulative PnL over time (per-trade basis)."""
    fig, ax = plt.subplots(figsize=(14, 6))

    trades = result.trades
    exit_times = [t.exit_time for t in trades]
    pnls = [t.pnl for t in trades]
    cum_pnl = np.cumsum(pnls)

    # Step line for cumulative PnL
    ax.step(exit_times, cum_pnl, where="post", color="#00d4aa", linewidth=1.5)

    # Fill green above zero, red below zero
    ax.fill_between(
        exit_times, cum_pnl, 0,
        where=cum_pnl >= 0, step="post",
        alpha=0.2, color="#00d4aa",
    )
    ax.fill_between(
        exit_times, cum_pnl, 0,
        where=cum_pnl < 0, step="post",
        alpha=0.2, color="#ff4444",
    )

    # Markers colored by win/loss
    colors = ["#00d4aa" if p > 0 else "#ff4444" for p in pnls]
    ax.scatter(exit_times, cum_pnl, c=colors, s=40, zorder=5, edgecolors="white", linewidths=0.5)

    # Zero line
    ax.axhline(0, color="white", linestyle="--", alpha=0.4)

    metrics = result.metrics
    total_pnl = metrics.get("total_pnl", cum_pnl[-1])
    win_rate = metrics.get("win_rate", 0)
    title = (
        f"Cumulative PnL | "
        f"Total: {'+' if total_pnl >= 0 else ''}${total_pnl:,.2f} | "
        f"Win Rate: {win_rate:.1f}% | "
        f"{len(trades)} trades"
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL (USDT)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()

    path = os.path.join(result.config.output_dir, "cumulative_pnl.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
