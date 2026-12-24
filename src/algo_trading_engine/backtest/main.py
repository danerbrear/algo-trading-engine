import argparse
import os
import sys
import traceback
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pandera.errors import SchemaError, SchemaErrors

from algo_trading_engine.options_handler import OptionsHandler

from algo_trading_engine.strategy import Strategy
from ._models import Benchmark
from algo_trading_engine.vo import Position
from algo_trading_engine.data_retriever import DataRetriever
from algo_trading_engine.enums import BarTimeInterval
from algo_trading_engine.models.config import VolumeConfig, VolumeStats
from algo_trading_engine.models import EngineConfig, OverallPerformanceStats, StrategyPerformanceStats
from algo_trading_engine.logging import configure_logger, get_logger
from algo_trading_engine.logging.logger import log_and_echo
from algo_trading_engine._internal.common.progress_tracker import ProgressTracker, set_global_progress_tracker
from algo_trading_engine.gui import RunObserver
from ._strategy_builder import StrategyFactory, create_strategy_from_args
from algo_trading_engine._internal.common.trading_engine import TradingEngine
from algo_trading_engine._internal.util.market_clock import market_now, market_time
from algo_trading_engine._internal.util.date_formats import DateFormats
from algo_trading_engine.models.config import BacktestConfig as BacktestConfigDTO, PaperTradingConfig
from algo_trading_engine.models.metrics import PerformanceMetrics, PositionStats


class BacktestEngine(TradingEngine):
    """
    BacktestEngine is a class that runs a backtest on a given dataset and model.
    """

    def __init__(
        self,
        strategy: Strategy,
        initial_capital: float = 100000,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        max_position_size: Optional[float] = None,
        volume_config: Optional[VolumeConfig] = None,
        enable_progress_tracking: bool = True,
        quiet_mode: bool = True,
        bar_interval=None,
        benchmark_data: Optional[pd.DataFrame] = None,
        observer: RunObserver | None = None,
        plot_config=None,
        config: Optional[EngineConfig] = None,
    ):
        if strategy.universe is None and strategy.dynamic_universe is None:
            raise ValueError("Strategy has no universe")
        super().__init__(strategy, strategy.clock_universe(), config=config, bar_interval=bar_interval)
        self._capital = initial_capital
        self.initial_capital = initial_capital  # Store initial capital for reporting
        # Naive US/Eastern, like the bar index they are compared against.
        self.start_date = start_date if start_date is not None else market_now()
        self.end_date = end_date if end_date is not None else market_now()
        self.positions = []
        self.total_positions = 0
        self.benchmark = Benchmark(initial_capital)
        self.benchmark_data = benchmark_data
        self.max_position_size = max_position_size
        self.daily_returns = []  # Track daily returns for Sharpe Ratio calculation
        self.previous_capital = initial_capital  # Track previous day's capital

        # Volume validation configuration and statistics
        self.volume_config = volume_config or VolumeConfig(min_volume=10)
        self.volume_stats = VolumeStats(
            options_checked=0, positions_rejected_volume=0, positions_rejected_closure_volume=0, skipped_closures=0
        )

        # Progress tracking
        self.enable_progress_tracking = enable_progress_tracking
        self.quiet_mode = quiet_mode
        self.progress_tracker = None
        self.observer = observer
        self.plot_config = plot_config

        # Position tracking for statistics
        self.closed_positions = []

    @property
    def strategy(self) -> Strategy:
        """Get the strategy being used by this engine."""
        return self._strategy

    @strategy.setter
    def strategy(self, value: Strategy):
        """Set the strategy for this engine."""
        self._strategy = value

    @property
    def capital(self) -> float:
        """Get current capital."""
        return self._capital

    @capital.setter
    def capital(self, value: float):
        """Set the capital for this engine."""
        self._capital = value

    @classmethod
    def from_config(cls, config: Union[BacktestConfigDTO, PaperTradingConfig]) -> "BacktestEngine":
        """
        Create BacktestEngine from configuration.

        Handles all data fetching, strategy creation, and setup internally.
        Child projects only need to provide configuration.

        Args:
            config: BacktestConfig DTO with all necessary parameters

        Returns:
            Configured BacktestEngine instance ready to run

        Raises:
            ValueError: If configuration is invalid or data fetching fails
            SchemaError, SchemasError: If the data fetched doesn't match the strategy's specified schema
            SystemExit: If loaded market data fails schema validation
        """
        if not isinstance(config, BacktestConfigDTO):
            raise TypeError("BacktestEngine.from_config requires BacktestConfig")
        log_level = "info" if config.quiet_mode else "debug"
        configure_logger("backtest", log_level=log_level, observer=config.observer)

        retriever = DataRetriever(use_cache=config.use_cache)
        options_handler = OptionsHandler(
            api_key=config.api_key,
            use_free_tier=config.use_free_tier,
        )

        # Internal: Extract methods as callables (no imports needed by child repos)
        get_contract_list_for_date = options_handler.get_contract_list_for_date
        get_option_bar = options_handler.get_option_bar
        get_options_chain = options_handler.get_options_chain

        # Internal: Create or use provided strategy
        if isinstance(config.strategy_type, str):
            # Create strategy from string name
            strategy = create_strategy_from_args(
                strategy_name=config.strategy_type,
                get_contract_list_for_date=get_contract_list_for_date,
                get_option_bar=get_option_bar,
                get_options_chain=get_options_chain,
                stop_loss=config.stop_loss,
                profit_target=config.profit_target,
            )
            if strategy is None:
                raise ValueError(f"Failed to create strategy: {config.strategy_type}")
        else:
            # Strategy instance provided - inject callables if strategy expects them
            strategy = config.strategy_type
            strategy.get_contract_list_for_date = get_contract_list_for_date
            strategy.get_option_bar = get_option_bar
            strategy.get_options_chain = get_options_chain

        strategy.use_snapshot_for_current_bar = False

        fetch_start = (config.start_date - strategy.get_warm_up_period_timedelta(config.bar_interval)).strftime(
            DateFormats.ISO_DATE
        )
        fetch_end = config.end_date.strftime(DateFormats.ISO_DATE)

        strategy.set_treasury_rates(retriever.load_treasury_rates(config.start_date, config.end_date))
        if strategy.universe is not None:
            strategy.universe.prepare(retriever, config.bar_interval, fetch_start, fetch_end)
        if strategy.dynamic_universe is not None:
            strategy.dynamic_universe.prepare(retriever, config.bar_interval, fetch_start, fetch_end)
        strategy.set_plot_config(config.plot_config)

        static_symbols: set[str] = set()
        if strategy.universe is not None:
            for symbol in strategy.universe.symbols:
                frame = strategy.universe.frame(symbol)
                get_logger().info(f"Data shape for {symbol}")
                get_logger().info(f"Data describe ({symbol}):\n{frame.describe().to_string()}")
                get_logger().info(f"Data head ({symbol}):\n{frame.head(5).to_string()}")
                get_logger().info(f"Data tail ({symbol}):\n{frame.tail(5).to_string()}")
                static_symbols.add(symbol)

        benchmark_ticker = config.benchmark_ticker
        if benchmark_ticker is None and strategy.universe is not None and len(strategy.universe.symbols) == 1:
            benchmark_ticker = strategy.universe.symbols[0]

        benchmark_data: Optional[pd.DataFrame] = None
        if benchmark_ticker and strategy.universe is not None and benchmark_ticker in static_symbols:
            benchmark_data = strategy.universe.frame(benchmark_ticker)
        elif benchmark_ticker:
            benchmark_data = retriever.fetch_data_for_period(
                benchmark_ticker,
                config.bar_interval,
                config.start_date.strftime(DateFormats.ISO_DATE),
                config.end_date.strftime(DateFormats.ISO_DATE),
            )
            if benchmark_data is None or len(benchmark_data) == 0:
                get_logger().warning(f"Failed to fetch benchmark data for {benchmark_ticker}")
                benchmark_data = None
            else:
                get_logger().info(f"Loaded benchmark data for {benchmark_ticker}: {len(benchmark_data)} bars")

        # Create engine first so we can inject engine methods into strategy
        engine = cls(
            strategy=strategy,
            initial_capital=config.initial_capital,
            start_date=config.start_date,
            end_date=config.end_date,
            max_position_size=config.max_position_size,
            volume_config=config.volume_config,
            enable_progress_tracking=config.enable_progress_tracking,
            quiet_mode=config.quiet_mode,
            bar_interval=config.bar_interval,
            benchmark_data=benchmark_data,
            observer=config.observer,
            plot_config=config.plot_config,
            config=config,
        )

        # Inject engine methods into strategy
        if hasattr(strategy, "compute_exit_price"):
            strategy.compute_exit_price = engine.compute_exit_price
        if hasattr(strategy, "get_current_volumes_for_position"):
            strategy.get_current_volumes_for_position = engine.get_current_volumes_for_position

        return engine

    def run(self) -> bool:
        """
        Run the backtest.
        """
        log_level = "info" if self.quiet_mode else "debug"
        configure_logger("backtest", log_level=log_level, observer=self.observer)

        # Bars in [start_date, end_date] via label slice on the frame — Index[datetime:]
        # hits DatetimeArray slicing and raises on current pandas.
        clock = self.strategy.clock_universe()
        if self.bar_interval is None:
            raise ValueError("bar_interval is required to run a backtest")
        date_range = clock.clock(self.start_date, self.end_date, self.bar_interval)
        if len(date_range) == 0:
            get_logger().error("No rows in data for configured start/end range")
            return False

        if self.benchmark_data is None or self.benchmark_data.empty:
            get_logger().error("Benchmark data is required to run a backtest")
            return False
        benchmark_source = self.benchmark_data
        benchmark_ts_start = pd.Timestamp(self.start_date)
        benchmark_ts_end = pd.Timestamp(self.end_date)
        benchmark_range = benchmark_source.loc[benchmark_ts_start:benchmark_ts_end].index
        if len(benchmark_range) == 0:
            get_logger().error("No benchmark rows in configured start/end range")
            return False
        self.benchmark.set_start_price(benchmark_source.loc[benchmark_range[0], "Close"])

        # Initialize progress tracker if enabled
        if self.enable_progress_tracking:
            # Determine unit based on bar interval
            unit = "bar" if self.bar_interval and self.bar_interval != BarTimeInterval.DAY else "date"

            self.progress_tracker = ProgressTracker(
                total_dates=len(date_range),
                desc="Running Backtest",
                quiet_mode=self.quiet_mode,
                unit=unit,
                observer=self.observer,
            )
            set_global_progress_tracker(self.progress_tracker)

        range_start = market_time(date_range[0])
        range_end = market_time(date_range[-1])
        get_logger().info(f"Running backtest on {len(date_range)} trading days")
        get_logger().info(f"   Date range: {range_start.date()} to {range_end.date()}")

        dynamic = self.strategy.dynamic_universe
        for _, date in enumerate(date_range):
            if dynamic is not None:
                dynamic.load_bar(market_time(date))
                if not dynamic.symbols:
                    continue

            positions_tuple = tuple(self.positions)

            if self.progress_tracker:
                self.progress_tracker.update(current_date=date)

            try:
                self.strategy.on_new_date(date, positions_tuple, self._add_position, self._remove_position)
            except Exception as e:
                error_msg = f"Error in on_new_date: {e}"
                get_logger().error(error_msg)
                get_logger().error(traceback.format_exc())
                return False

            self.check_univeral_close_conditions(date, self._remove_position)

        self._end()

        return True

    def get_performance_metrics(self) -> PerformanceMetrics:
        """
        Get performance statistics for the backtest.

        Returns:
            PerformanceMetrics object with all performance data
        """
        # Calculate overall stats
        overall_stats = self._calculate_overall_statistics()
        strategy_stats = self._calculate_strategy_statistics()

        # Calculate final return
        final_return = self.capital - self.initial_capital
        final_return_pct = (final_return / self.initial_capital) * 100

        # Calculate Sharpe Ratio
        sharpe_ratio = self._calculate_sharpe_ratio()

        # Calculate max drawdown
        max_drawdown = overall_stats.max_drawdown

        # Convert closed positions to PositionStats
        position_stats_list = []
        for pos in self.closed_positions:
            position_stats = PositionStats(
                strategy_type=pos["strategy_type"],
                entry_date=pos["entry_date"],
                exit_date=pos["exit_date"],
                entry_price=pos["entry_price"],
                exit_price=pos["exit_price"],
                return_dollars=pos["return_dollars"],
                return_percentage=pos["return_percentage"],
                days_held=pos["days_held"],
                max_risk=pos["max_risk"],
            )
            position_stats_list.append(position_stats)

        return PerformanceMetrics(
            total_return=final_return,
            total_return_pct=final_return_pct,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=overall_stats.win_rate,
            total_positions=self.total_positions,
            closed_positions=position_stats_list,
            strategy_stats=strategy_stats,
            overall_stats=overall_stats,
            benchmark_return=self.benchmark.get_return_dollars(),
            benchmark_return_pct=self.benchmark.get_return_percentage(),
            expected_value=overall_stats.expected_value,
        )

    def get_positions(self) -> List[Position]:
        """
        Get current open positions.

        Returns:
            List of currently open Position objects
        """
        return self.positions.copy()

    def _end(self):
        """
        On end, execute strategy and close any remaining positions.
        """
        get_logger().info(f"Closing backtest - {len(self.positions)} positions remaining")

        if self.benchmark_data is None or self.benchmark_data.empty:
            raise ValueError("Benchmark data is required to finalize the backtest")
        benchmark_source = self.benchmark_data
        benchmark_ts_end = pd.Timestamp(self.end_date)
        benchmark_end_range = benchmark_source.loc[:benchmark_ts_end].index
        if len(benchmark_end_range) == 0:
            raise ValueError("No benchmark data through end_date")
        benchmark_end_price = benchmark_source.loc[benchmark_end_range[-1], "Close"]
        self.benchmark.set_end_price(benchmark_end_price)

        last_session = market_time(benchmark_end_range[-1])
        get_logger().info(f"   Last benchmark session: {last_session.date()}")
        get_logger().info(f"   Last benchmark close: ${benchmark_end_price:.2f}")

        self.strategy.on_end(self.positions, self._remove_position, last_session)

        # Calculate final performance metrics
        initial_capital = self.initial_capital  # Use the initial capital from the constructor
        final_return = self.capital - initial_capital
        final_return_pct = (final_return / initial_capital) * 100

        # Calculate Sharpe Ratio
        sharpe_ratio = self._calculate_sharpe_ratio()

        # Close progress tracker if it exists
        if self.progress_tracker:
            self.progress_tracker.close()
            set_global_progress_tracker(None)

        # Volume validation statistics
        if self.volume_config.enable_volume_validation:
            volume_summary = self.volume_stats.get_summary()
            get_logger().info("Volume Validation Statistics:")
            get_logger().info(f"   Options checked: {volume_summary['options_checked']}")
            get_logger().info(
                f"   Position opens rejected due to volume: {volume_summary['positions_rejected_volume']}"
            )
            get_logger().info(
                f"   Position closures rejected due to volume: {volume_summary['positions_rejected_closure_volume']}"
            )
            get_logger().info(f"   Skipped closures: {volume_summary['skipped_closures']}")
            get_logger().info(f"   Total rejections: {volume_summary['total_rejections']}")
            get_logger().info(f"   Volume rejection rate: {volume_summary['rejection_rate']:.1f}%")

        # Position performance statistics
        if self.closed_positions:
            self._print_position_statistics()

        expected_value = self._calculate_overall_statistics().expected_value if self.closed_positions else None

        benchmark_return_pct = self.benchmark.get_return_percentage()
        if benchmark_return_pct is None:
            raise ValueError("Benchmark end price is not set")
        benchmark_return = self.benchmark.get_return_dollars()

        log_and_echo("Backtest Results Summary:")
        log_and_echo(f"   Benchmark return: {benchmark_return_pct:+.2f}%")
        log_and_echo(f"   Benchmark return dollars: ${benchmark_return:+.2f}")
        if self.bar_interval is None:
            raise ValueError("bar_interval is required to run a backtest")
        trading_days = len(self.strategy.clock_universe().clock(self.start_date, self.end_date, self.bar_interval))
        log_and_echo(f"   Trading Days: {trading_days}")
        log_and_echo(f"   Total positions: {self.total_positions}")
        log_and_echo(f"   Final capital: ${self.capital:.2f}")
        log_and_echo(f"   Total Return: ${final_return:+,.2f} ({final_return_pct:+.2f}%)")
        log_and_echo(f"   Sharpe Ratio: {sharpe_ratio:.3f}")
        log_and_echo(f"   Expected value: {'N/A' if expected_value is None else f'${expected_value:+,.2f}'}")

        if self.closed_positions and self.plot_config is not None:
            from algo_trading_engine.backtest._equity import (
                build_equity_curve_dataframe,
            )  # pylint: disable=import-outside-toplevel
            from algo_trading_engine.plotting import (
                build_plot_spec,
                show_plot,
            )  # pylint: disable=import-outside-toplevel
            from algo_trading_engine.plotting.spec import EQUITY_CURVE_NAME  # pylint: disable=import-outside-toplevel

            frame = build_equity_curve_dataframe(self.closed_positions, self.initial_capital)
            if not frame.empty:
                spec = build_plot_spec(
                    frame,
                    name=EQUITY_CURVE_NAME,
                    title="Equity Curve",
                    y_label="Equity ($)",
                )
                strategy_specs = list(self.plot_config.specs or [])
                show_plot([*strategy_specs, spec], config=self.plot_config)

        if self.observer is not None:
            self.observer.result(
                {
                    "benchmark_return_pct": f"{benchmark_return_pct:+.2f}%",
                    "benchmark_return_dollars": f"${benchmark_return:+.2f}",
                    "trading_days": str(trading_days),
                    "total_positions": str(self.total_positions),
                    "final_capital": f"${self.capital:.2f}",
                    "total_return": f"${final_return:+,.2f} ({final_return_pct:+.2f}%)",
                    "sharpe_ratio": f"{sharpe_ratio:.3f}",
                    "expected_value": "N/A" if expected_value is None else f"${expected_value:+,.2f}",
                }
            )

    def _add_position(self, position: Position):
        """
        Add a position to the positions. Rejects positions with insufficient volume and determines position size based
        on capital provided to the backtest.
        """

        # Volume validation - check all options in the spread
        if self.volume_config.enable_volume_validation and position.legs:
            for option in position.legs:
                if not self._validate_option_volume(option):
                    get_logger().warning(f"Volume validation failed: {option.symbol} has insufficient volume")
                    self.volume_stats = self.volume_stats.increment_rejected_positions()
                    return  # Reject the position

        try:
            position_size = self.strategy.get_position_size(position, self.capital)
        except NotImplementedError:
            # Intentional default capability
            position_size = self._get_position_size(position)

        if position_size == 0:
            get_logger().info("Not enough capital to add position. Position size is 0.")
            return

        position.set_quantity(position_size)

        # Capital is starting equity + realized P&L only; no cash-flow adjustment at open.
        # Position sizing already gatekeeps capacity via max risk.
        max_risk = position.max_risk_dollars_per_contract()
        if max_risk is not None and self.capital < max_risk * position_size:
            raise ValueError("Not enough capital to add position")

        get_logger().info(f"Adding position: {position.__str__()}")

        self.positions.append(position)
        self.total_positions += 1

        self.strategy.on_add_position_success(position)

    def _remove_position(
        self,
        date: datetime,
        position: Position,
        exit_price: float,
        underlying_price: Optional[float] = None,
        current_volumes: Optional[Sequence[int | None]] = None,
    ):
        """
        Remove a position from the positions list with enhanced current date volume validation.

        Args:
            date: Date at which the position is being closed
            position: Position to remove
            exit_price: Price at which the position is being closed
            underlying_price: Price of the underlying at the time of exit
            current_volumes: List of current volume data for each option in position.legs
        """
        # Enhanced volume validation - check all options in the spread with current date data
        if self.volume_config.enable_volume_validation and position.legs and current_volumes:
            volume_validation_failed = False
            failed_options = []

            # Increment options checked counter for each option in the spread
            for option in position.legs:
                self.volume_stats = self.volume_stats.increment_options_checked()

            for option, current_volume in zip(position.legs, current_volumes):
                if current_volume is None or current_volume < self.volume_config.min_volume:
                    volume_validation_failed = True
                    failed_options.append(option.symbol)

            if volume_validation_failed:
                get_logger().warning(
                    f"Volume validation failed for position closure: {', '.join(failed_options)} have insufficient volume"
                )
                self.volume_stats = self.volume_stats.increment_rejected_closures()

                # Skip closing the position for this date due to insufficient volume unless expired
                if position.get_days_to_expiration(date) > 0:
                    get_logger().warning(f"Skipping position closure for {date.date()} due to insufficient volume")
                    return  # Skip closure and keep position open

        if position not in self.positions:
            raise ValueError(f"Could not find position to close within open positions. {position}")

        # Calculate the return for this position due to assignment
        if position.get_days_to_expiration(date) < 1:
            if underlying_price is None:
                raise ValueError(f"Underlying price not provided for position {position}")

            position_return = position.get_return_dollars_from_assignment(underlying_price)
            get_logger().info(f"   Position closed by assignment: {position}")
        else:
            if exit_price is None:  # Allows for exit price to be 0 - possible if ATM and OTM market price are equal
                raise ValueError("Exit price not provided for the unexpired position")
            position_return = position.get_return_dollars(exit_price)

        # Apply realized P&L (polymorphic via Position subclass return methods above).
        self.capital += position_return

        # Calculate daily return and add to tracking
        daily_return = (self.capital - self.previous_capital) / self.previous_capital
        self.daily_returns.append(daily_return)
        self.previous_capital = self.capital

        # Track closed position for statistics
        max_risk = position.max_risk_dollars_per_contract()
        return_pct = (position_return / max_risk) * 100 if (position.quantity and max_risk is not None) else 0
        closed_position_data = {
            "strategy_type": position.strategy_type,
            "entry_date": position.entry_date,
            "exit_date": date,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "return_dollars": position_return,
            "return_percentage": return_pct,
            "days_held": position.get_days_held(date),
            "max_risk": max_risk,
        }
        self.closed_positions.append(closed_position_data)

        # Remove the position
        self.positions.remove(position)

        # Log the position closure
        get_logger().info(f"   Position closed: {position.__str__()}")
        get_logger().info(f"     Entry: ${position.entry_price:.2f} | Exit: ${exit_price:.2f}")
        get_logger().info(f"     Return: ${position_return:+.2f} | Capital: ${self.capital:.2f}")

        self.strategy.on_remove_position_success(date, position, exit_price, underlying_price, current_volumes)

    def _get_position_size(self, position: Position) -> int:
        """
        Default position size calculation for positions that don't have a get_position_size method.
        Get the number of contracts to buy or sell for a position based on the max position size and the current capital.
        """
        if self.max_position_size is None:
            return 1

        max_position_capital = self.capital * self.max_position_size
        max_risk = position.max_risk_dollars_per_contract()
        if max_risk is None or max_risk <= 0:
            return 1
        return int(max_position_capital / max_risk)

    def _calculate_sharpe_ratio(self) -> float:
        """
        Calculate the Sharpe Ratio based on daily returns.

        Returns:
            float: Sharpe Ratio (annualized)
        """
        if not self.daily_returns:
            return 0.0

        # Convert daily returns to numpy array
        returns = np.array(self.daily_returns)

        # Calculate mean and standard deviation of returns
        mean_return = np.mean(returns)
        std_return = np.std(returns, ddof=1)  # Use sample standard deviation

        # Avoid division by zero
        if std_return == 0:
            return 0.0

        # Calculate Sharpe Ratio (assuming risk-free rate of 0 for simplicity)
        # Annualize by multiplying by sqrt(252) for trading days
        sharpe_ratio = (mean_return / std_return) * np.sqrt(252)

        return sharpe_ratio

    def _validate_option_volume(self, option) -> bool:
        """
        Validate if an option has sufficient volume for trading.

        Note: Data fetching is handled by the Strategy class. This method
        only validates the volume data that is already present in the option.
        """
        self.volume_stats = self.volume_stats.increment_options_checked()

        if option.volume is None:
            return False
        return option.volume >= self.volume_config.min_volume

    def _print_position_statistics(self):
        """Print comprehensive position performance statistics"""
        overall_stats = self._calculate_overall_statistics()
        strategy_stats = self._calculate_strategy_statistics()
        log_and_echo("Position Performance Statistics:")
        overall_stats.print_summary()
        for stats in strategy_stats:
            stats.print_summary()

    def _calculate_overall_statistics(self) -> "OverallPerformanceStats":
        """Calculate overall performance statistics"""
        total_positions = len(self.closed_positions)
        total_return = sum(pos["return_dollars"] for pos in self.closed_positions)
        winning_positions = [pos for pos in self.closed_positions if pos["return_dollars"] > 0]

        win_rate = len(winning_positions) / total_positions * 100 if total_positions > 0 else 0
        avg_return = total_return / total_positions if total_positions > 0 else 0
        min_dd, mean_dd, max_dd = self._calculate_drawdown_stats(self.closed_positions, self.initial_capital)

        return OverallPerformanceStats(
            total_positions=total_positions,
            win_rate=win_rate,
            total_pnl=total_return,
            average_return=avg_return,
            min_drawdown=min_dd,
            mean_drawdown=mean_dd,
            max_drawdown=max_dd,
            expected_value=self._calculate_expected_value(self.closed_positions),
        )

    def _calculate_strategy_statistics(self) -> List["StrategyPerformanceStats"]:
        """Calculate performance statistics for each strategy type"""
        strategy_data = {}

        # Group positions by strategy type
        for pos in self.closed_positions:
            strategy_type = pos["strategy_type"]
            if strategy_type not in strategy_data:
                strategy_data[strategy_type] = []
            strategy_data[strategy_type].append(pos)

        # Calculate statistics for each strategy
        strategy_stats = []
        for strategy_type, positions in strategy_data.items():
            total_return = sum(pos["return_dollars"] for pos in positions)
            winning_positions = [pos for pos in positions if pos["return_dollars"] > 0]

            win_rate = len(winning_positions) / len(positions) * 100 if positions else 0
            avg_return = total_return / len(positions) if positions else 0
            min_dd, mean_dd, max_dd = self._calculate_drawdown_stats(positions, self.initial_capital)

            stats = StrategyPerformanceStats(
                strategy_type=strategy_type,
                positions_count=len(positions),
                win_rate=win_rate,
                total_pnl=total_return,
                average_return=avg_return,
                min_drawdown=min_dd,
                mean_drawdown=mean_dd,
                max_drawdown=max_dd,
                expected_value=self._calculate_expected_value(positions),
            )
            strategy_stats.append(stats)

        return strategy_stats

    def _calculate_expected_value(self, positions: List[dict]) -> Optional[float]:
        """Expectancy in dollars per trade from the closed-position results.

        (win rate × average win) − (loss rate × average loss). Both rates use
        every position in the set. A flat result is neither a win nor a loss.
        Average loss is the mean losing result as a positive amount.
        """
        if not positions:
            return None
        wins = [pos["return_dollars"] for pos in positions if pos["return_dollars"] > 0]
        losses = [pos["return_dollars"] for pos in positions if pos["return_dollars"] < 0]
        count = len(positions)
        win_rate = len(wins) / count
        loss_rate = len(losses) / count
        average_win = sum(wins) / len(wins) if wins else 0.0
        average_loss = abs(sum(losses) / len(losses)) if losses else 0.0
        return (win_rate * average_win) - (loss_rate * average_loss)

    def _calculate_drawdown_stats(self, positions: List[dict], initial_capital: float) -> tuple[float, float, float]:
        """
        Calculate drawdown statistics from closed positions.

        Returns:
            Tuple of (min_drawdown, mean_drawdown, max_drawdown) as percentages
        """
        if not positions:
            return 0.0, 0.0, 0.0

        drawdowns = []
        peak_capital = initial_capital
        current_capital = initial_capital

        for pos in positions:
            current_capital += pos["return_dollars"]
            if current_capital > peak_capital:
                peak_capital = current_capital

            # Only calculate drawdown if we have a positive peak and current value is below peak
            if peak_capital > 0 and current_capital < peak_capital:
                drawdown = (peak_capital - current_capital) / peak_capital * 100
                drawdowns.append(drawdown)

        if not drawdowns:
            return 0.0, 0.0, 0.0

        min_dd = min(drawdowns)
        mean_dd = sum(drawdowns) / len(drawdowns)
        max_dd = max(drawdowns)

        return min_dd, mean_dd, max_dd

    def _handle_insufficient_volume_closure(self, position: Position, date: datetime) -> bool:
        """
        Handle position closure when volume is insufficient.

        Args:
            position: The position to close
            date: The date of closure

        Returns:
            bool: True if closure should be skipped, False if closure should proceed
        """
        if self.volume_config.skip_closure_on_insufficient_volume:
            get_logger().warning(
                f"Skipping closure of position {position.__str__()} for {date.date()} due to insufficient volume"
            )
            self.volume_stats = self.volume_stats.increment_skipped_closures()
            return True
        else:
            get_logger().warning(
                f"Proceeding with closure of position {position.__str__()} despite insufficient volume"
            )
            return False


def parse_arguments():
    """Parse command line arguments for backtest configuration"""
    parser = argparse.ArgumentParser(description="Run backtest with specified strategy")
    parser.add_argument(
        "--strategy",
        choices=StrategyFactory.get_available_strategies(),
        default="credit_spread",
        help="Strategy to use for backtesting",
    )
    parser.add_argument("--stop-loss", type=float, default=None, help="Stop loss percentage")
    parser.add_argument("--profit-target", type=float, default=None, help="Profit target percentage")
    parser.add_argument("--initial-capital", type=float, default=3000, help="Initial capital for backtesting")
    parser.add_argument(
        "--max-position-size", type=float, default=0.40, help="Maximum position size as fraction of capital"
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date for backtest (YYYY-MM-DD). Defaults to one year before today if not provided.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date for backtest (YYYY-MM-DD). Defaults to today if not provided.",
    )
    parser.add_argument("--symbol", type=str, default="SPY", help="Symbol to trade")
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Benchmark ticker for buy-and-hold comparison (defaults to trading symbol)",
    )
    parser.add_argument("--verbose", action="store_true", default=False, help="Run in quiet mode")
    parser.add_argument(
        "-f",
        "--free",
        action="store_true",
        default=False,
        help="Use free tier rate limiting (13 second timeout between API requests)",
    )

    return parser.parse_args()


def main():
    """Main entry point for backtest CLI."""
    # Parse command line arguments
    args = parse_arguments()

    # Set default dates if not provided
    today = market_now()
    if args.start_date is None:
        # Default to one year before today
        start_date = today - timedelta(days=365)
    else:
        start_date = datetime.strptime(args.start_date, DateFormats.ISO_DATE)

    if args.end_date is None:
        # Default to today
        end_date = today
    else:
        end_date = datetime.strptime(args.end_date, DateFormats.ISO_DATE)

    # Get API key from environment
    api_key = os.getenv("POLYGON_API_KEY")

    # Create configuration using BacktestConfig (same as examples)
    config = BacktestConfigDTO(
        initial_capital=args.initial_capital,
        start_date=start_date,
        end_date=end_date,
        strategy_type=args.strategy,
        max_position_size=args.max_position_size,
        api_key=api_key,
        use_free_tier=args.free,
        quiet_mode=not args.verbose,
        stop_loss=args.stop_loss,
        profit_target=args.profit_target,
        benchmark_ticker=args.benchmark,
    )

    # CLI startup lines to stdout so user sees them; run() configures logger and logs to backtest.log
    print(f"Starting backtest with strategy: {args.strategy}")
    print(f"   Date range: {start_date.date()} to {end_date.date()}")
    print(f"   Symbol: {args.symbol}")
    print(f"   Initial capital: ${args.initial_capital:,.2f}")
    print(f"   Max position size: {args.max_position_size * 100:.1f}%")
    if args.benchmark:
        print(f"   Benchmark: {args.benchmark}")
    if args.stop_loss:
        print(f"   Stop loss: {args.stop_loss * 100:.1f}%")
    if args.profit_target:
        print(f"   Profit target: {args.profit_target * 100:.1f}%")
    print()

    try:
        engine = BacktestEngine.from_config(config)
        success = engine.run()

        if success:
            print("Backtest completed successfully!")
            sys.exit(0)
        else:
            print("Backtest failed!")
            sys.exit(1)
    except KeyboardInterrupt:
        print("Backtest interrupted by user.")
        sys.exit(1)
    except (SchemaError, SchemaErrors) as e:
        print(f"Error during backtest while validating the fetched data: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error during backtest: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
