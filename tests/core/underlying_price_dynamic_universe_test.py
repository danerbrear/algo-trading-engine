from datetime import datetime
from typing import Sequence
from unittest.mock import Mock, patch

import pandas as pd

from algo_trading_engine.backtest.main import BacktestEngine
from algo_trading_engine.enums import BarTimeInterval
from algo_trading_engine.strategy import Strategy
from algo_trading_engine.vo.universe import DynamicUniverse


class _Store:
    def symbols_for(self, when: datetime) -> Sequence[str]:
        del when
        return ["QQQ"]


class _DynamicOnlyStrategy(Strategy):
    def __init__(self):
        super().__init__(universe_store=_Store())

    def on_new_date(self, date, positions, add_position, remove_position):
        del date, positions, add_position, remove_position

    def on_end(self, positions, remove_position, date):
        del positions, remove_position, date


def _session_frame(close: float) -> pd.DataFrame:
    return pd.DataFrame({"Close": [close]}, index=pd.DatetimeIndex([datetime(2026, 6, 2)]))


def _engine() -> BacktestEngine:
    return BacktestEngine(
        strategy=_DynamicOnlyStrategy(),
        initial_capital=10000,
        start_date=datetime(2026, 6, 2),
        end_date=datetime(2026, 6, 2),
        enable_progress_tracking=False,
        quiet_mode=True,
        bar_interval=BarTimeInterval.DAY,
        benchmark_data=_session_frame(100.0),
    )


def _dynamic_universe(engine: BacktestEngine) -> DynamicUniverse:
    universe = engine.strategy.dynamic_universe
    assert isinstance(universe, DynamicUniverse)
    return universe


def test_historical_price_uses_loaded_dynamic_frame():
    engine = _engine()
    universe = _dynamic_universe(engine)
    universe._symbols = ("QQQ",)
    universe._frames = {"QQQ": _session_frame(410.5)}

    with patch("algo_trading_engine._internal.common.trading_engine.DataRetriever") as retriever_cls:
        price = engine._get_current_underlying_price(datetime(2026, 6, 2), "QQQ")

    assert price == 410.5
    retriever_cls.assert_not_called()


def test_historical_price_fetches_symbol_after_it_leaves_dynamic_universe():
    engine = _engine()
    universe = _dynamic_universe(engine)
    universe._symbols = ("QQQ",)
    universe._frames = {"QQQ": _session_frame(410.5)}
    retriever = Mock()
    retriever.fetch_data_for_period.return_value = _session_frame(512.25)

    with patch(
        "algo_trading_engine._internal.common.trading_engine.DataRetriever",
        return_value=retriever,
    ):
        price = engine._get_current_underlying_price(datetime(2026, 6, 2), "SPY")

    assert price == 512.25
    retriever.fetch_data_for_period.assert_called_once_with(
        "SPY",
        BarTimeInterval.DAY,
        "2026-06-02",
        "2026-06-02",
    )
