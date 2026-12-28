"""
Trading engine interfaces and implementations.

This module provides the abstract base class for trading engines
and concrete implementations for backtesting and paper trading.
"""

from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Sequence, Union
from datetime import datetime, timedelta
import pandas as pd

from algo_trading_engine import DataRetriever, Strategy
from algo_trading_engine._internal.util.market_clock import market_now
from algo_trading_engine._internal.util.date_formats import DateFormats
from algo_trading_engine.logging import get_logger
from algo_trading_engine.enums import BarTimeInterval, UniversalCloseCondition
from algo_trading_engine.models import EngineConfig
from algo_trading_engine.models.config import BacktestConfig, PaperTradingConfig
from algo_trading_engine.dto import OptionBarDTO
from algo_trading_engine.vo import Position, Universe

# Minimum calendar lookback for LSTM / feature history in paper trading (aligned with prior default).
DEFAULT_PAPER_TRADING_LSTM_LOOKBACK_DAYS = 120


def compute_paper_trading_fetch_start_date(
    now: datetime,
    strategy: Strategy,
    bar_interval: BarTimeInterval,
    lstm_lookback_days: int = DEFAULT_PAPER_TRADING_LSTM_LOOKBACK_DAYS,
) -> str:
    """
    First calendar date (YYYY-MM-DD) for historical data fetch in paper trading.

    Mirrors backtest behavior: extend the window backward by
    ``strategy.get_warm_up_period_timedelta(bar_interval)`` from the effective
    end date (here, ``now``), and ensure at least ``lstm_lookback_days`` of
    history for models that need a fixed window.
    """
    lstm_start = now - timedelta(days=lstm_lookback_days)
    warmup_start = now - strategy.get_warm_up_period_timedelta(bar_interval)
    earliest = min(lstm_start, warmup_start)
    return earliest.strftime(DateFormats.ISO_DATE)


def make_rt_option_bar(
    options_handler,
) -> Callable[[str, str], Optional[OptionBarDTO]]:
    """
    Build a near-real-time option bar callable for live/paper trading.

    The returned callable fetches current prices via the Polygon snapshot endpoint, which is
    inherently "now" and takes no date. It returns None when no snapshot price is available
    (no historical /aggs fallback). Callers branch on Strategy.use_snapshot_for_current_bar,
    which BacktestConfig sets False and PaperTradingConfig sets True.
    """

    def _get_rt_option_bar(symbol: str, ticker: str) -> Optional[OptionBarDTO]:
        return options_handler.get_option_snapshot(symbol, ticker)

    return _get_rt_option_bar


def optional_static_universe(strategy: Strategy) -> Optional[Universe]:
    """Return ``strategy``'s static universe, or None when it has none."""
    try:
        return strategy.universe
    except ValueError:
        return None


def optional_dynamic_universe(strategy: Strategy) -> Optional[Universe]:
    """Return ``strategy``'s dynamic universe, or None when it has none."""
    try:
        return strategy.dynamic_universe
    except ValueError:
        return None


class TradingEngine(ABC):
    """
    Abstract base class for trading engines.

    Both backtesting and paper trading engines implement this interface,
    allowing for unified usage patterns.
    """

    def __init__(
        self,
        strategy: Strategy,
        universe: Universe,
        config: Optional[EngineConfig],
        bar_interval: Optional["BarTimeInterval"] = None,
    ):
        self._strategy = strategy
        self._universe = universe
        self._config = config
        self.bar_interval = bar_interval

        strategy.get_current_underlying_price = self._get_current_underlying_price
        if bar_interval is not None:
            strategy.option_bar_timespan = bar_interval

        self.precompute_indicators()

    @property
    def universe(self) -> Universe:
        """Clock universe used for the bar calendar (static when present)."""
        return self._universe

    @property
    @abstractmethod
    def strategy(self) -> Strategy:
        """Get the strategy being used by this engine."""

    @abstractmethod
    def run(self) -> bool:
        """
        Execute the trading simulation.

        Returns:
            True if execution completed successfully, False otherwise
        """

    @abstractmethod
    def get_positions(self) -> List[Position]:
        """
        Get current open positions.

        Returns:
            List of currently open Position objects
        """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Union[BacktestConfig, PaperTradingConfig]) -> "TradingEngine":
        """
        Create trading engine from configuration.

        Factory method that handles all data fetching, strategy creation, and setup.
        Child projects only need to provide configuration.

        Args:
            config: Configuration DTO (BacktestConfig or PaperTradingConfig)

        Returns:
            Configured TradingEngine instance ready to run

        Raises:
            ValueError: If configuration is invalid or data fetching fails
        """

    def precompute_indicators(self) -> None:
        """Vectorized indicator fill from the static universe frames per indicator symbols."""
        if not self._strategy.indicators:
            return
        static = optional_static_universe(self._strategy)
        if static is None:
            return
        bar_count = 0
        symbol_count = 0
        for indicator in self._strategy.indicators:
            for symbol in indicator.symbols:
                try:
                    frame = static.frame(symbol)
                except KeyError as exc:
                    raise ValueError(f"Cannot precompute indicators without data for {symbol}") from exc
                if frame.empty:
                    raise ValueError(f"Cannot precompute indicators without data for {symbol}")
                indicator.precompute(frame)
                bar_count += len(frame)
                symbol_count += 1
        get_logger().info(
            f"Indicator precompute complete: {len(self._strategy.indicators)} indicator(s), "
            f"{bar_count} bar(s) across {symbol_count} symbol(s)"
        )

    def get_current_volumes_for_position(
        self, position: Position, date: Optional[datetime] = None
    ) -> list[Optional[int]]:
        """
        Return the volume already stored on each leg.

        ``Strategy._update_positions`` refreshes those volumes for ``date`` before
        close checks, so this does not fetch another option bar.
        """
        current_volumes = position.stored_volumes()
        if not current_volumes:
            return []

        as_of = date.date() if date is not None else None
        for volume in current_volumes:
            if volume is None:
                get_logger().warning(f"No volume on {position} for {as_of}")
        return current_volumes

    def compute_exit_price(self, position: Position, date: datetime) -> Optional[float]:
        """
        Compute exit price for a position on a specific date.

        Uses the quote ``Strategy._update_positions`` stored on each leg.

        Args:
            position: Position to compute exit price for
            date: Date to compute exit price on

        Returns:
            Exit price or None if unavailable
        """
        try:
            underlying_price = self.strategy.get_current_underlying_price(
                date,
                position.symbol,
            )
            exit_price = position.exit_price_from_leg_quotes(underlying_price)
            return float(exit_price) if exit_price is not None else None

        except Exception as e:
            get_logger().warning(f"Error computing exit price: {e}")
            return None

    def check_univeral_close_conditions(
        self,
        date: datetime,
        remove_position: Optional[Strategy.RemovePositionCallback] = None,
    ) -> None:
        """
        Check if the position should be closed due to universal close conditions.

        ``remove_position`` closes the position when a condition is met. When omitted, a met
        condition is logged and the position is left open.
        """
        for position in self.get_positions():
            current_underlying_price = self.strategy.get_current_underlying_price(date, position.symbol)
            # Get current volumes for this specific position
            current_volumes = self.get_current_volumes_for_position(position, date)
            volume_snapshot = tuple(current_volumes) if current_volumes is not None else None

            # Compute exit price for profit target and stop loss checks
            exit_price = self.compute_exit_price(position, date)

            def close_position(
                close_price: float,
                underlying_price: Optional[float] = None,
                position: Position = position,
                current_volumes: Optional[Sequence[Optional[int]]] = volume_snapshot,
            ) -> None:
                if remove_position is None:
                    get_logger().warning(
                        f"Close condition met for {position} but no remove_position callable was provided"
                    )
                    return
                remove_position(date, position, close_price, underlying_price, current_volumes)

            if self._should_close_due_to_assignment(position, date):
                get_logger().info(f"Position {str(position)} expired or near expiration")
                close_position(0.0, current_underlying_price)
            elif self._should_close_due_to_profit_target(position, exit_price):
                get_logger().info(f"Profit target hit for {str(position)} at exit {exit_price}")
                close_position(exit_price if exit_price is not None else 0.0)
            elif self._should_close_due_to_stop(position, exit_price):
                get_logger().info(f"Stop loss hit for {str(position)} at exit {exit_price}")
                close_position(exit_price if exit_price is not None else 0.0)

    def _get_current_underlying_price(self, date: datetime, symbol: str) -> Optional[float]:
        """
        Fetch and return the live price if the date is the current date, otherwise return last_price for the date.

        This method is injected into strategies so they can get current underlying prices
        without needing to manage DataRetriever themselves.

        Args:
            date: Date to get price for
            symbol: Symbol to fetch price for (e.g., 'SPY')

        Returns:
            Current underlying price as float, or None if unavailable

        Raises:
            ValueError: If live price fetch fails and date is current date
        """
        current_date = market_now().date()
        if date.date() == current_date:
            try:
                use_cache = True
                config = self._config
                if config is not None and hasattr(config, "use_cache"):
                    use_cache = config.use_cache

                data_retriever = DataRetriever(use_cache=use_cache)
                live_price = data_retriever.get_live_price(symbol)
            except Exception as e:
                raise ValueError(f"Failed to fetch live price from DataRetriever: {e}") from e

            if live_price is not None:
                return live_price
            else:
                raise ValueError("Failed to fetch live price from DataRetriever.")
        else:
            # Historical date - return Close price from data
            frame = self._strategy_frame(symbol)
            if frame is None:
                frame = self._fetch_historical_frame(symbol, date)
            if frame is None:
                return None
            return self._close_from_frame(frame, date)

    def _strategy_frame(self, symbol: str) -> Optional[pd.DataFrame]:
        for universe in (optional_static_universe(self._strategy), optional_dynamic_universe(self._strategy)):
            if universe is None:
                continue
            try:
                return universe.frame(symbol)
            except KeyError:
                continue
        return None

    def _fetch_historical_frame(self, symbol: str, date: datetime) -> Optional[pd.DataFrame]:
        """Fetch the bar for a symbol that is no longer in the loaded universe."""
        if self.bar_interval is None:
            return None
        use_cache = True
        config = self._config
        if config is not None and hasattr(config, "use_cache"):
            use_cache = config.use_cache
        session_date = date.strftime(DateFormats.ISO_DATE)
        try:
            fetched = DataRetriever(use_cache=use_cache).fetch_data_for_period(
                symbol,
                self.bar_interval,
                session_date,
                session_date,
            )
        except ValueError:
            return None
        if fetched is None or fetched.empty:
            return None
        return fetched

    def _close_from_frame(self, frame: pd.DataFrame, date: datetime) -> float:
        try:
            return float(frame.loc[date]["Close"])
        except (KeyError, IndexError):
            try:
                return float(frame.loc[frame.index <= date]["Close"].iloc[-1])
            except (IndexError, KeyError) as e:
                raise ValueError(f"Could not find price data for date {date.date()}") from e

    def _should_close_due_to_assignment(self, position: Position, date: datetime) -> bool:
        if UniversalCloseCondition.ASSIGNMENT not in self.strategy.universal_close_conditions:
            return False
        try:
            return position.is_expired(date)
        except Exception:
            return False

    def _should_close_due_to_profit_target(self, position: Position, exit_price: Optional[float]) -> bool:
        if UniversalCloseCondition.PROFIT_TARGET not in self.strategy.universal_close_conditions:
            return False
        if exit_price is None or self.strategy.profit_target is None:
            return False
        return position.profit_target_hit(self.strategy.profit_target, exit_price)

    def _should_close_due_to_stop(self, position: Position, exit_price: Optional[float]) -> bool:
        if UniversalCloseCondition.STOP_LOSS not in self.strategy.universal_close_conditions:
            return False
        if exit_price is None or self.strategy.stop_loss is None:
            return False
        return position.stop_loss_hit(self.strategy.stop_loss, exit_price)
