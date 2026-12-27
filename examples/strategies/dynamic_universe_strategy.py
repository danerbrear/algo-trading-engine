from datetime import datetime
from decimal import Decimal
from typing import Sequence

from algo_trading_engine import Strategy
from algo_trading_engine.enums import StrategyType
from algo_trading_engine.logging import get_logger
from algo_trading_engine.vo import create_position


class WeekdayUniverseStore:
    """SPY on Monday/Wednesday/Friday, QQQ on Tuesday/Thursday."""

    def symbols_for(self, when: datetime) -> Sequence[str]:
        weekday = when.weekday()
        if weekday in (0, 2, 4):
            return ["SPY"]
        if weekday in (1, 3):
            return ["QQQ"]
        return []


class DynamicUniverseStrategy(Strategy):
    """
    Example strategy whose trade list comes from a store on each bar.

    The strategy buys the current universe symbol when it has no shares,
    and sells once that symbol leaves the universe.
    """

    def __init__(self, profit_target=0.5, stop_loss=0.6):
        super().__init__(profit_target, stop_loss, universe_store=WeekdayUniverseStore())

    def on_new_date(self, date, positions, add_position, remove_position):
        super().on_new_date(date, positions, add_position, remove_position)
        if self.dynamic_universe is None:
            raise ValueError(f"{type(self).__name__} has no dynamic universe")

        active_symbols = set(self.dynamic_universe.symbols)
        for position in positions:
            if position.symbol not in active_symbols:
                self._close_position(date, position, remove_position)

        for symbol in self.dynamic_universe.symbols:
            close = Decimal(str(self.dynamic_universe.frame(symbol)["Close"].iloc[-1]))
            get_logger().info(f"{date}: {symbol} close={close}")
            symbol_positions = tuple(p for p in positions if p.symbol == symbol)
            if len(symbol_positions) == 0:
                self._try_open_position(date, add_position, symbol)

    def on_end(self, positions, remove_position, date):
        for position in positions:
            self._close_position(date, position, remove_position)

    def _try_open_position(self, date: datetime, add_position, symbol: str):
        current_price = self.get_current_underlying_price(date, symbol)
        if current_price is None:
            return

        position = create_position(
            symbol=symbol,
            strategy_type=StrategyType.LONG_STOCK,
            entry_date=date,
            entry_price=current_price,
        )
        add_position(position)

    def _close_position(self, date: datetime, position, remove_position):
        exit_price = self.compute_exit_price(position, date)
        underlying = self.get_current_underlying_price(date, position.symbol)
        remove_position(
            date,
            position,
            exit_price if exit_price is not None else 0.0,
            underlying_price=underlying,
        )
