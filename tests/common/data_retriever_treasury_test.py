"""Treasury rate loading: one resolved span per cache file, Yahoo fetch on a miss."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import shutil
import tempfile

from algo_trading_engine.data_retriever import (
    IRX_SYMBOL,
    TNX_SYMBOL,
    YF_YIELD_INDEX_SCALE,
    DataRetriever,
)

YFINANCE_TZ = "America/New_York"


@pytest.fixture
def temp_cache_dir():
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def mock_cache_manager(temp_cache_dir):
    def _mock_get_cache_dir(_self, *subdirs):
        cache_dir = temp_cache_dir.joinpath(*subdirs)
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    with patch(
        "algo_trading_engine._internal.common.cache.cache_manager.CacheManager.get_cache_dir",
        _mock_get_cache_dir,
    ):
        yield temp_cache_dir


def _history_frame(closes: list[float], start: str, freq: str = "D") -> pd.DataFrame:
    index = pd.date_range(start=start, periods=len(closes), freq=freq, tz=YFINANCE_TZ)
    return pd.DataFrame({"Close": closes}, index=index)


def _span_frame(days: list[datetime], irx_close: float, tnx_close: float) -> pd.DataFrame:
    index = pd.DatetimeIndex([pd.Timestamp(day) for day in days])
    return pd.DataFrame(
        {
            "IRX_1Y": [irx_close / YF_YIELD_INDEX_SCALE] * len(days),
            "TNX_10Y": [tnx_close / YF_YIELD_INDEX_SCALE] * len(days),
        },
        index=index,
    )


def _save_span(retriever: DataRetriever, start: datetime, end: datetime, frame: pd.DataFrame) -> None:
    retriever._save_treasury_span(start, end, frame)


class TestLoadTreasuryRates:
    def test_covering_span_skips_yahoo(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        start = datetime(2024, 1, 2)
        end = datetime(2024, 1, 4)
        _save_span(
            retriever,
            start,
            end,
            _span_frame([datetime(2024, 1, 2), datetime(2024, 1, 4)], 44.0, 40.0),
        )

        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker:
            result = retriever.load_treasury_rates(start, end)

        mock_ticker.assert_not_called()
        assert result is not None
        assert len(result.rates_data) == 2
        assert float(result.get_risk_free_rate(datetime(2024, 1, 2))) == pytest.approx(0.044)

    def test_miss_writes_span_and_second_call_hits_cache(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        start = datetime(2024, 1, 2)
        end = datetime(2024, 1, 3)
        irx_history = _history_frame([44.85, 44.90], "2024-01-02")
        tnx_history = _history_frame([40.00, 40.10], "2024-01-02")

        def _ticker_side_effect(symbol: str) -> MagicMock:
            mock = MagicMock()
            if symbol == IRX_SYMBOL:
                mock.history.return_value = irx_history
            elif symbol == TNX_SYMBOL:
                mock.history.return_value = tnx_history
            else:
                mock.history.return_value = pd.DataFrame()
            return mock

        with patch("algo_trading_engine.data_retriever.yf.Ticker", side_effect=_ticker_side_effect) as mock_ticker:
            result = retriever.load_treasury_rates(start, end)

        assert mock_ticker.call_count == 2
        assert result is not None
        assert float(result.get_risk_free_rate(datetime(2024, 1, 2))) == pytest.approx(0.04485)

        rates_dir = mock_cache_manager / "treasury" / "rates"
        assert (rates_dir / "2024-01-02_2024-01-03_treasury_rates.pkl").exists()
        assert not list(rates_dir.glob("2024-01-02_treasury_rates.pkl"))

        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker_cached:
            second = retriever.load_treasury_rates(start, end)

        mock_ticker_cached.assert_not_called()
        assert second is not None
        assert len(second.rates_data) == 2

    def test_span_with_a_gap_day_is_not_refetched(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        start = datetime(2024, 1, 2)
        end = datetime(2024, 1, 4)
        irx_history = _history_frame([44.85, 44.90], "2024-01-02", freq="2D")
        tnx_history = _history_frame([40.00, 40.10], "2024-01-02", freq="2D")

        def _ticker_side_effect(symbol: str) -> MagicMock:
            mock = MagicMock()
            mock.history.return_value = irx_history if symbol == IRX_SYMBOL else tnx_history
            return mock

        with patch("algo_trading_engine.data_retriever.yf.Ticker", side_effect=_ticker_side_effect):
            first = retriever.load_treasury_rates(start, end)

        assert first is not None
        assert len(first.rates_data) == 2

        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker:
            second = retriever.load_treasury_rates(start, end)

        mock_ticker.assert_not_called()
        assert second is not None
        assert len(second.rates_data) == 2

    def test_partial_span_fetches_only_the_uncovered_tail(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        cached_start = datetime(2024, 1, 2)
        _save_span(retriever, cached_start, cached_start, _span_frame([cached_start], 44.0, 40.0))
        end = datetime(2024, 1, 4)
        irx_history = _history_frame([44.85, 44.90], "2024-01-03")
        tnx_history = _history_frame([40.00, 40.10], "2024-01-03")
        history_calls: list[tuple] = []

        def _ticker_side_effect(symbol: str) -> MagicMock:
            mock = MagicMock()

            def _history(*_args, **kwargs):
                history_calls.append((symbol, kwargs.get("start"), kwargs.get("end")))
                if symbol == IRX_SYMBOL:
                    return irx_history
                return tnx_history

            mock.history.side_effect = _history
            return mock

        with patch("algo_trading_engine.data_retriever.yf.Ticker", side_effect=_ticker_side_effect):
            result = retriever.load_treasury_rates(cached_start, end)

        assert result is not None
        assert len(result.rates_data) == 3
        assert history_calls
        assert history_calls[0][1] == pd.Timestamp("2024-01-03")
        rates_dir = mock_cache_manager / "treasury" / "rates"
        assert (rates_dir / "2024-01-02_2024-01-04_treasury_rates.pkl").exists()

    def test_per_day_cache_files_are_ignored(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        day = datetime(2024, 1, 2)
        retriever.cache_manager.save_date_to_cache(
            day,
            _span_frame([day], 44.0, 40.0),
            "_treasury_rates",
            "treasury",
            "rates",
        )
        irx_history = _history_frame([44.85], "2024-01-02")
        tnx_history = _history_frame([40.00], "2024-01-02")

        def _ticker_side_effect(symbol: str) -> MagicMock:
            mock = MagicMock()
            mock.history.return_value = irx_history if symbol == IRX_SYMBOL else tnx_history
            return mock

        with patch("algo_trading_engine.data_retriever.yf.Ticker", side_effect=_ticker_side_effect) as mock_ticker:
            result = retriever.load_treasury_rates(day, day)

        assert mock_ticker.call_count == 2
        assert result is not None
        assert float(result.get_risk_free_rate(day)) == pytest.approx(0.04485)

    def test_use_cache_false_does_not_write(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=False)
        start = datetime(2024, 1, 2)
        irx_history = _history_frame([44.85], "2024-01-02")
        tnx_history = _history_frame([40.00], "2024-01-02")

        def _ticker_side_effect(symbol: str) -> MagicMock:
            mock = MagicMock()
            mock.history.return_value = irx_history if symbol == IRX_SYMBOL else tnx_history
            return mock

        with patch("algo_trading_engine.data_retriever.yf.Ticker", side_effect=_ticker_side_effect):
            result = retriever.load_treasury_rates(start, start)

        assert result is not None
        rates_dir = mock_cache_manager / "treasury" / "rates"
        assert not list(rates_dir.glob("*.pkl"))

    def test_empty_yahoo_uses_closest_span_within_seven_days(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        cached = datetime(2024, 1, 1)
        _save_span(retriever, cached, cached, _span_frame([cached], 44.0, 40.0))
        target = datetime(2024, 1, 5)

        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = pd.DataFrame()
            result = retriever.load_treasury_rates(target, target)

        assert result is not None
        assert len(result.rates_data) == 1

    def test_empty_yahoo_returns_none_when_closest_span_is_beyond_seven_days(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        cached = datetime(2023, 12, 1)
        _save_span(retriever, cached, cached, _span_frame([cached], 44.0, 40.0))
        target = datetime(2024, 1, 10)

        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = pd.DataFrame()
            result = retriever.load_treasury_rates(target, target)

        assert result is None
