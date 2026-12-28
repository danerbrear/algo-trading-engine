"""Tests for Universe validation and post_load hooks."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import Mock

import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from algo_trading_engine.enums import BarTimeInterval
from algo_trading_engine.vo.universe import DynamicUniverse, StaticUniverse


def _ohlcv_frame(rows: int = 5, start: str = "2024-01-02") -> pd.DataFrame:
    index = pd.date_range(start, periods=rows, freq="B")
    return pd.DataFrame(
        {
            "Open": [100.0] * rows,
            "High": [101.0] * rows,
            "Low": [99.0] * rows,
            "Close": [100.5] * rows,
            "Volume": [1_000_000.0] * rows,
            "Dividends": [0.0] * rows,
            "Stock Splits": [0.0] * rows,
            "Capital Gains": [0.0] * rows,
        },
        index=index,
    )


class TestStaticUniverse:
    def test_empty_symbols_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one symbol"):
            StaticUniverse([])

    def test_schema_failure_propagates(self) -> None:
        universe = StaticUniverse(["SPY"])
        bad = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2024-01-02", periods=2, freq="B"))
        with pytest.raises(SchemaError):
            universe.replace("SPY", bad)

    def test_post_load_runs_before_validation(self) -> None:
        def double_close(symbol: str, data: pd.DataFrame) -> pd.DataFrame:
            del symbol
            out = data.copy()
            out["Close"] = out["Close"] * 2
            return out

        universe = StaticUniverse(["SPY"], post_load=double_close)
        universe.replace("SPY", _ohlcv_frame())
        assert universe.frame("SPY")["Close"].iloc[0] == pytest.approx(201.0)

    def test_post_load_extra_columns_rejected(self) -> None:
        def add_derived(symbol: str, data: pd.DataFrame) -> pd.DataFrame:
            del symbol
            out = data.copy()
            out["Derived"] = out["Close"] * 2
            return out

        universe = StaticUniverse(["SPY"], post_load=add_derived)
        with pytest.raises(SchemaErrors):
            universe.replace("SPY", _ohlcv_frame())

    def test_timestamps_union(self) -> None:
        universe = StaticUniverse(["A", "B"])
        universe.replace("A", _ohlcv_frame(3))
        later = _ohlcv_frame(3)
        later.index = pd.date_range("2024-01-10", periods=3, freq="B")
        universe.replace("B", later)
        stamps = universe.timestamps()
        assert len(stamps) == 6

    def test_prepare_fetches_each_symbol(self) -> None:
        universe = StaticUniverse(["SPY", "QQQ"])
        retriever = Mock()
        retriever.fetch_data_for_period.side_effect = lambda sym, *_a, **_k: _ohlcv_frame(2)
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-02", "2024-01-10")
        assert retriever.fetch_data_for_period.call_count == 2
        assert len(universe.frame("SPY")) == 2


class _SequenceStore:
    def __init__(self, mapping: dict[datetime, list[str]]):
        self._mapping = mapping
        self.calls: list[datetime] = []

    def symbols_for(self, when: datetime) -> list[str]:
        self.calls.append(when)
        return list(self._mapping.get(when, []))


class TestDynamicUniverse:
    def test_store_called_with_bar_time(self) -> None:
        when = datetime(2024, 1, 3)
        store = _SequenceStore({when: ["SPY"]})
        universe = DynamicUniverse(store)
        retriever = Mock()
        retriever.fetch_data_for_period.return_value = _ohlcv_frame(1, start="2024-01-03")
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-03", "2024-01-03")
        universe.load_bar(when)
        assert store.calls == [when]

    def test_previous_symbol_dropped_on_next_bar(self) -> None:
        bar1 = datetime(2024, 1, 2)
        bar2 = datetime(2024, 1, 3)
        store = _SequenceStore({bar1: ["AAA"], bar2: ["BBB"]})
        universe = DynamicUniverse(store)
        retriever = Mock()
        retriever.fetch_data_for_period.side_effect = [
            _ohlcv_frame(1, start="2024-01-02"),
            _ohlcv_frame(1, start="2024-01-03"),
        ]
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-02", "2024-01-03")
        universe.load_bar(bar1)
        assert universe.symbols == ("AAA",)
        universe.load_bar(bar2)
        assert universe.symbols == ("BBB",)
        assert "AAA" not in universe._frames

    def test_fetch_failure_drops_symbol(self) -> None:
        when = datetime(2024, 1, 2)
        store = _SequenceStore({when: ["BAD"]})
        universe = DynamicUniverse(store)
        retriever = Mock()
        retriever.fetch_data_for_period.side_effect = ValueError("no data")
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-02", "2024-01-02")
        universe.load_bar(when)
        assert universe.symbols == ()

    def test_multi_row_fetch_stored_as_single_bar(self) -> None:
        when = datetime(2024, 1, 4)
        store = _SequenceStore({when: ["SPY"]})
        universe = DynamicUniverse(store)
        retriever = Mock()
        retriever.fetch_data_for_period.return_value = _ohlcv_frame(3, start="2024-01-02")
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-02", "2024-01-04")
        universe.load_bar(when)
        frame = universe.frame("SPY")
        assert len(frame) == 1

    def test_empty_store_clears_frames(self) -> None:
        when = datetime(2024, 1, 2)
        store = _SequenceStore({when: []})
        universe = DynamicUniverse(store)
        retriever = Mock()
        universe.prepare(retriever, BarTimeInterval.DAY, "2024-01-02", "2024-01-02")
        universe.load_bar(when)
        assert universe.symbols == ()
        assert not universe._frames
