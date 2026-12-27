from datetime import datetime
from pathlib import Path
import importlib.util

import pytest

from algo_trading_engine.vo.universe import DynamicUniverse

_STRATEGY_PATH = Path(__file__).resolve().parents[2] / "examples" / "strategies" / "dynamic_universe_strategy.py"
_SPEC = importlib.util.spec_from_file_location("dynamic_universe_strategy", _STRATEGY_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load dynamic universe strategy from {_STRATEGY_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
DynamicUniverseStrategy = _MODULE.DynamicUniverseStrategy
WeekdayUniverseStore = _MODULE.WeekdayUniverseStore


class TestWeekdayUniverseStore:
    def test_spy_on_monday_wednesday_friday(self):
        store = WeekdayUniverseStore()
        assert store.symbols_for(datetime(2026, 6, 1)) == ["SPY"]
        assert store.symbols_for(datetime(2026, 6, 3)) == ["SPY"]
        assert store.symbols_for(datetime(2026, 6, 5)) == ["SPY"]

    def test_qqq_on_tuesday_thursday(self):
        store = WeekdayUniverseStore()
        assert store.symbols_for(datetime(2026, 6, 2)) == ["QQQ"]
        assert store.symbols_for(datetime(2026, 6, 4)) == ["QQQ"]

    def test_empty_on_weekend(self):
        store = WeekdayUniverseStore()
        assert store.symbols_for(datetime(2026, 6, 6)) == []
        assert store.symbols_for(datetime(2026, 6, 7)) == []


class TestDynamicUniverseStrategy:
    def test_uses_dynamic_universe_only(self):
        strategy = DynamicUniverseStrategy()
        assert strategy.universe is None
        assert isinstance(strategy.dynamic_universe, DynamicUniverse)

    def test_on_new_date_raises_when_dynamic_universe_missing(self):
        strategy = DynamicUniverseStrategy()
        strategy.dynamic_universe = None
        with pytest.raises(ValueError, match="no dynamic universe"):
            strategy.on_new_date(datetime(2026, 6, 1), (), lambda _position: None, lambda *_args, **_kwargs: None)
