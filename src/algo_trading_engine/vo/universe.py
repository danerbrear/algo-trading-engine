"""Universe: symbol selection, validated market-data frames, and optional post-load enrichment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Optional, Protocol

import pandas as pd
from pandera.pandas import Column, DataFrameSchema

from algo_trading_engine._internal.util.date_formats import DateFormats
from algo_trading_engine._internal.util.market_clock import market_index, market_time, session_dates
from algo_trading_engine.enums import BarTimeInterval

if TYPE_CHECKING:
    from algo_trading_engine.data_retriever import DataRetriever

UniverseSet = list[str]
PostLoadCallback = Callable[[str, pd.DataFrame], pd.DataFrame]


class UniverseStore(Protocol):
    """Returns universe membership for a single bar."""

    def symbols_for(self, when: datetime) -> Sequence[str]:
        """Symbols to trade on bar ``when``."""
        ...


def identity_post_load(symbol: str, data: pd.DataFrame) -> pd.DataFrame:
    """Return ``data`` unchanged (default ``post_load``)."""
    del symbol
    return data


def default_ohlcv_schema() -> DataFrameSchema:
    """Pandera schema for ``Ticker.history(start=..., end=..., interval=...)``.

    yfinance defaults are ``auto_adjust=True`` and ``actions=True``, which always
    include dividends and splits. ``Capital Gains`` is present for ETFs and mutual funds.
    """
    return DataFrameSchema(
        {
            "Open": Column(float, coerce=True),
            "High": Column(float, coerce=True),
            "Low": Column(float, coerce=True),
            "Close": Column(float, coerce=True),
            "Volume": Column(float, coerce=True),
            "Dividends": Column(float, coerce=True),
            "Stock Splits": Column(float, coerce=True),
            "Capital Gains": Column(float, coerce=True, required=False),
        },
        strict=True,
    )


class Universe(ABC):
    """Validated market-data frames with bar-driven membership and loading."""

    def __init__(
        self,
        *,
        schema: Optional[DataFrameSchema] = None,
        post_load: Optional[PostLoadCallback] = None,
    ):
        self.schema = schema if schema is not None else default_ohlcv_schema()
        self.post_load = post_load if post_load is not None else identity_post_load
        self._symbols: tuple[str, ...] = ()
        self._frames: dict[str, pd.DataFrame] = {}

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @abstractmethod
    def prepare(
        self,
        retriever: DataRetriever,
        bar_interval: BarTimeInterval,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> None:
        """Configure loading; static universes fetch the full range here."""

    @abstractmethod
    def load_bar(self, when: datetime) -> None:
        """Load data for a single bar (no-op for static universes after ``prepare``)."""

    @abstractmethod
    def clock(
        self,
        start: datetime,
        end: datetime,
        bar_interval: BarTimeInterval,
    ) -> pd.DatetimeIndex:
        """Bar timestamps to visit between ``start`` and ``end`` inclusive."""

    def replace(self, symbol: str, data: pd.DataFrame) -> None:
        """Run ``post_load``, validate, and store a frame for ``symbol``."""
        key = symbol.upper()
        if key not in self._symbols:
            raise ValueError(f"Symbol {symbol!r} is not in this universe")
        enriched = self.post_load(key, data)
        self._frames[key] = self.schema.validate(enriched)

    def frame(self, symbol: str) -> pd.DataFrame:
        """Return the stored frame for ``symbol``."""
        key = symbol.upper()
        if key not in self._frames:
            raise KeyError(f"No loaded frame for {symbol!r}; call prepare() or load_bar() first")
        return self._frames[key]

    def timestamps(self) -> pd.DatetimeIndex:
        """Sorted union of bar timestamps across all stored frames."""
        if not self._frames:
            return pd.DatetimeIndex([])
        indices = [market_index(frame) for frame in self._frames.values()]
        union = indices[0]
        for index in indices[1:]:
            union = union.union(index)
        return pd.DatetimeIndex(union.sort_values())

    def has_bar(self, symbol: str, when: datetime) -> bool:
        """Whether ``symbol`` has a bar at ``when``."""
        try:
            frame = self.frame(symbol)
        except KeyError:
            return False
        return when in market_index(frame)

    def bar_timestamp_at_or_before(self, symbol: str, when: datetime) -> Optional[datetime]:
        """Latest bar time for ``symbol`` at or before ``when``."""
        frame = self.frame(symbol)
        index = market_index(frame)
        candidates = index[index <= when]
        if len(candidates) == 0:
            return None
        return market_time(candidates[-1])


class StaticUniverse(Universe):
    """Fixed symbol list loaded once for a date range."""

    def __init__(
        self,
        universe_set: UniverseSet,
        *,
        schema: Optional[DataFrameSchema] = None,
        post_load: Optional[PostLoadCallback] = None,
    ):
        if not universe_set:
            raise ValueError("StaticUniverse requires at least one symbol")
        super().__init__(schema=schema, post_load=post_load)
        self._symbols = tuple(s.upper() for s in universe_set)

    def prepare(
        self,
        retriever: DataRetriever,
        bar_interval: BarTimeInterval,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> None:
        """Fetch, enrich, validate, and store a frame for every symbol."""
        self._frames.clear()
        for symbol in self._symbols:
            raw = retriever.fetch_data_for_period(symbol, bar_interval, start_date, end_date)
            self.replace(symbol, raw)

    def load_bar(self, when: datetime) -> None:
        del when

    def clock(self, start: datetime, end: datetime, bar_interval: BarTimeInterval) -> pd.DatetimeIndex:
        del bar_interval
        stamps = self.timestamps()
        ts_start = pd.Timestamp(start)
        ts_end = pd.Timestamp(end)
        return pd.DatetimeIndex(stamps[(stamps >= ts_start) & (stamps <= ts_end)])


class DynamicUniverse(Universe):
    """Per-bar membership from a store; fetches only the current bar and drops prior frames."""

    def __init__(
        self,
        store: UniverseStore,
        *,
        schema: Optional[DataFrameSchema] = None,
        post_load: Optional[PostLoadCallback] = None,
    ):
        super().__init__(schema=schema, post_load=post_load)
        self._store = store
        self._retriever: Optional[DataRetriever] = None
        self._bar_interval: Optional[BarTimeInterval] = None

    def prepare(
        self,
        retriever: DataRetriever,
        bar_interval: BarTimeInterval,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> None:
        self._retriever = retriever
        self._bar_interval = bar_interval
        del start_date, end_date
        self._frames.clear()
        self._symbols = ()

    def load_bar(self, when: datetime) -> None:
        if self._retriever is None or self._bar_interval is None:
            raise RuntimeError("Call prepare() before load_bar()")

        self._frames.clear()
        raw_symbols = self._store.symbols_for(when)
        self._symbols = tuple(s.upper() for s in raw_symbols)

        session_date = when.strftime(DateFormats.ISO_DATE)
        loaded: list[str] = []
        for symbol in self._symbols:
            try:
                raw = self._retriever.fetch_data_for_period(
                    symbol,
                    self._bar_interval,
                    session_date,
                    session_date,
                )
            except ValueError:
                continue
            if raw.empty:
                continue
            sliced = self._slice_bar_frame(raw, when, self._bar_interval)
            if sliced is None or sliced.empty:
                continue
            self.replace(symbol, sliced)
            loaded.append(symbol)
        self._symbols = tuple(loaded)

    def clock(self, start: datetime, end: datetime, bar_interval: BarTimeInterval) -> pd.DatetimeIndex:
        if bar_interval == BarTimeInterval.DAY:
            day_start = datetime(start.year, start.month, start.day)
            day_end = datetime(end.year, end.month, end.day)
            days = pd.date_range(day_start, day_end, freq="D")
            return pd.DatetimeIndex(days)

        stamps: list[datetime] = []
        day = datetime(start.year, start.month, start.day)
        end_day = datetime(end.year, end.month, end.day)
        while day <= end_day:
            session_open = day.replace(hour=9, minute=30, second=0, microsecond=0)
            session_close = day.replace(hour=16, minute=0, second=0, microsecond=0)
            cursor = session_open
            if bar_interval == BarTimeInterval.HOUR:
                step = timedelta(hours=1)
            elif bar_interval == BarTimeInterval.MINUTE:
                step = timedelta(minutes=1)
            else:
                raise ValueError(f"Unsupported bar interval: {bar_interval}")
            while cursor <= session_close:
                bar_start = bar_interval.bar_start(cursor)
                if start <= bar_start <= end:
                    stamps.append(bar_start)
                cursor += step
            day += timedelta(days=1)
        return pd.DatetimeIndex(sorted(set(stamps)))

    @staticmethod
    def _slice_bar_frame(
        data: pd.DataFrame,
        when: datetime,
        bar_interval: BarTimeInterval,
    ) -> Optional[pd.DataFrame]:
        index = market_index(data)
        if when in index:
            return data.loc[[when]].copy()
        if bar_interval == BarTimeInterval.DAY:
            day = datetime(when.year, when.month, when.day)
            day_matches = index[session_dates(index) == pd.Timestamp(day)]
            if len(day_matches) == 0:
                return None
            return data.loc[[day_matches[-1]]].copy()
        candidates = index[index <= when]
        if len(candidates) == 0:
            return None
        last = candidates[-1]
        if market_time(last) != bar_interval.bar_start(when):
            bar_when = bar_interval.bar_start(when)
            if market_time(last) != bar_when:
                return None
        return data.loc[[last]].copy()
