"""Empty dynamic-universe days still evaluate strategy exits."""

from datetime import datetime
from typing import Sequence
from unittest.mock import Mock, patch

import pandas as pd

from algo_trading_engine.backtest.main import BacktestEngine
from algo_trading_engine.enums import BarTimeInterval, StrategyType
from algo_trading_engine.strategy import Strategy
from algo_trading_engine.vo import create_position
from tests.conftest import load_strategy_frame


class _EmptyStore:
    def symbols_for(self, when: datetime) -> Sequence[str]:
        del when
        return []


class _ExitOnEmptyStrategy(Strategy):
    universe_set = ["SPY"]

    def __init__(self) -> None:
        super().__init__(universe_store=_EmptyStore())
        self.seen_dates: list[datetime] = []

    def on_new_date(self, date, positions, add_position, remove_position):
        super().on_new_date(date, positions, add_position, remove_position)
        del add_position
        self.seen_dates.append(date)
        active = set(self.dynamic_universe.symbols)
        for position in positions:
            if position.symbol in active:
                continue
            price = self.get_current_underlying_price(date, position.symbol)
            remove_position(date, position, price if price is not None else 0.0, underlying_price=price)

    def on_end(self, positions, remove_position, date):
        del positions, remove_position, date


def _session_frame(*closes: float) -> pd.DataFrame:
    index = pd.DatetimeIndex([datetime(2026, 6, 1), datetime(2026, 6, 2)][: len(closes)])
    return pd.DataFrame(
        {
            "Open": list(closes),
            "High": list(closes),
            "Low": list(closes),
            "Close": list(closes),
            "Volume": [1.0] * len(closes),
            "Dividends": [0.0] * len(closes),
            "Stock Splits": [0.0] * len(closes),
        },
        index=index,
    )


def test_empty_dynamic_universe_still_calls_on_new_date_and_closes_open_position():
    strategy = _ExitOnEmptyStrategy()
    spy = _session_frame(100.0, 101.0)
    load_strategy_frame(strategy, spy, symbol="SPY")
    strategy.dynamic_universe.prepare(Mock(), BarTimeInterval.DAY, "2026-06-01", "2026-06-02")

    engine = BacktestEngine(
        strategy=strategy,
        initial_capital=10000,
        start_date=datetime(2026, 6, 1),
        end_date=datetime(2026, 6, 2),
        enable_progress_tracking=False,
        quiet_mode=True,
        bar_interval=BarTimeInterval.DAY,
        benchmark_data=spy,
    )
    held = create_position(
        "QQQ",
        StrategyType.LONG_STOCK,
        datetime(2026, 6, 1),
        50.0,
    )
    held.set_quantity(1)
    engine.positions.append(held)
    engine.total_positions = 1

    retriever = Mock()
    retriever.fetch_data_for_period.return_value = _session_frame(50.0, 48.0)
    with patch(
        "algo_trading_engine._internal.common.trading_engine.DataRetriever",
        return_value=retriever,
    ):
        assert engine.run() is True

    assert [pd.Timestamp(ts).date() for ts in strategy.seen_dates] == [
        datetime(2026, 6, 1).date(),
        datetime(2026, 6, 2).date(),
    ]
    assert engine.positions == []
    assert len(engine.closed_positions) == 1
