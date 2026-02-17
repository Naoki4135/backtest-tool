"""Position tracking, equity curve, and trade log management."""

from datetime import datetime

from wickcatch.config import StrategyConfig, Trade, TradeStatus


class Portfolio:
    """Tracks cash, positions, and completed trades."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.cash = config.initial_capital
        self.trades: list[Trade] = []
        self.current_trade: Trade | None = None
        self.equity_curve: list[float] = []
        self.timestamps: list[datetime] = []
        self._cooldown_remaining = 0

    @property
    def has_position(self) -> bool:
        return self.current_trade is not None

    @property
    def cooldown_active(self) -> bool:
        return self._cooldown_remaining > 0

    def tick_cooldown(self) -> None:
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

    def open_trade(
        self, timestamp: datetime, entry_price: float
    ) -> Trade | None:
        """Open a new long trade at the given price.

        Returns the created Trade, or None if a position is already open.
        """
        if self.has_position and not self.config.allow_pyramiding:
            return None

        available = self.cash * (self.config.position_size_pct / 100.0)
        entry_fee = available * (self.config.fee_pct / 100.0)
        net_capital = available - entry_fee
        position_size = net_capital / entry_price

        sl_price = entry_price * (1 - self.config.stop_loss_pct / 100.0)
        tp_price = entry_price * (1 + self.config.take_profit_pct / 100.0)

        trade = Trade(
            entry_time=timestamp,
            entry_price=entry_price,
            position_size=position_size,
            position_value=available,
            stop_loss_price=sl_price,
            take_profit_price=tp_price,
            fees_paid=entry_fee,
            _max_price=entry_price,
            _trailing_sl=sl_price,
        )

        self.current_trade = trade
        self.cash -= available
        return trade

    def close_trade(
        self,
        timestamp: datetime,
        exit_price: float,
        status: TradeStatus,
    ) -> Trade | None:
        """Close the current trade at the given price."""
        trade = self.current_trade
        if trade is None:
            return None

        exit_value = trade.position_size * exit_price
        exit_fee = exit_value * (self.config.fee_pct / 100.0)
        trade.fees_paid += exit_fee

        gross_pnl = (exit_price - trade.entry_price) * trade.position_size
        trade.pnl = gross_pnl - trade.fees_paid
        trade.pnl_pct = (trade.pnl / trade.position_value) * 100.0
        trade.exit_time = timestamp
        trade.exit_price = exit_price
        trade.status = status

        self.cash += exit_value - exit_fee
        self.trades.append(trade)
        self.current_trade = None
        self._cooldown_remaining = self.config.cooldown_candles

        return trade

    def record_equity(self, timestamp: datetime, current_price: float) -> None:
        """Record the current equity value (cash + unrealized position value)."""
        equity = self.cash
        if self.current_trade is not None:
            unrealized = self.current_trade.position_size * current_price
            fee_if_closed = unrealized * (self.config.fee_pct / 100.0)
            equity += unrealized - fee_if_closed
        self.equity_curve.append(equity)
        self.timestamps.append(timestamp)
