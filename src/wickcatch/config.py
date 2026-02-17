"""Configuration dataclasses for the wick catch backtesting tool."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class TradeStatus(Enum):
    OPEN = "open"
    CLOSED_TP = "closed_tp"
    CLOSED_SL = "closed_sl"
    CLOSED_TIME = "closed_time"


@dataclass
class StrategyConfig:
    # Data parameters
    symbol: str = "BTC/USDT"
    timeframe: str = "5m"
    start_date: str = "2025-01-01"
    end_date: str = "2025-12-31"

    # Wick detection parameters
    wick_ratio_threshold: float = 0.65
    wick_atr_multiplier: float = 1.5
    min_wick_pct: float = 0.5
    atr_period: int = 14
    use_atr_filter: bool = True
    use_pct_filter: bool = True
    volume_filter_multiplier: float = 1.2

    # Trade parameters
    entry_mode: str = "close"
    take_profit_pct: float = 1.0
    stop_loss_pct: float = 0.5
    trailing_stop_pct: float = 0.0
    max_hold_candles: int = 0
    cooldown_candles: int = 3

    # Portfolio parameters
    initial_capital: float = 10000.0
    position_size_pct: float = 100.0
    fee_pct: float = 0.075
    allow_pyramiding: bool = False

    # Output parameters
    output_dir: str = "output"
    save_charts: bool = True
    verbose: bool = False


@dataclass
class Trade:
    entry_time: datetime
    entry_price: float
    position_size: float
    position_value: float
    stop_loss_price: float
    take_profit_price: float

    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    status: TradeStatus = TradeStatus.OPEN
    pnl: float = 0.0
    pnl_pct: float = 0.0
    fees_paid: float = 0.0
    hold_candles: int = 0
    max_favorable: float = 0.0
    max_adverse: float = 0.0
    _max_price: float = 0.0
    _trailing_sl: float = 0.0


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: list[float]
    timestamps: list[datetime]
    config: StrategyConfig
    metrics: dict = field(default_factory=dict)
