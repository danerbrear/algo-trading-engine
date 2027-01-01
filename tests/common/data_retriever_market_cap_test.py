"""Tests for DataRetriever.get_market_cap."""

import pickle
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from yfinance.exceptions import YFRateLimitError

from algo_trading_engine.data_retriever import DataRetriever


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


class _RateLimitedTicker:
    @property
    def info(self):
        raise YFRateLimitError()


class _BrokenTicker:
    @property
    def info(self):
        raise RuntimeError("yahoo down")


def _ticker_with_info(info):
    ticker = Mock()
    ticker.info = info
    return ticker


def _market_cap_cache_files(cache_root: Path) -> list[Path]:
    cache_dir = cache_root / "market_cap"
    if not cache_dir.exists():
        return []
    return sorted(cache_dir.glob("*.pkl"))


class TestGetMarketCap:
    def test_returns_decimal_from_market_cap(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        ticker = _ticker_with_info({"marketCap": 1500000000000})

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=ticker):
            result = retriever.get_market_cap("SPY")

        assert result == Decimal("1500000000000")
        assert isinstance(result, Decimal)

    @pytest.mark.parametrize("info", [{}, {"marketCap": None}])
    def test_returns_none_when_market_cap_missing_or_none(self, mock_cache_manager, info):
        retriever = DataRetriever(use_cache=True)
        ticker = _ticker_with_info(info)

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=ticker):
            result = retriever.get_market_cap("SPY")

        assert result is None
        assert _market_cap_cache_files(mock_cache_manager) == []

    def test_successful_fetch_writes_cache(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)
        ticker = _ticker_with_info({"marketCap": 1234567890})

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=ticker):
            result = retriever.get_market_cap("spy")

        cache_file = mock_cache_manager / "market_cap" / "SPY.pkl"
        assert cache_file.exists()
        with open(cache_file, "rb") as handle:
            cached = pickle.load(handle)
        assert cached == Decimal("1234567890")
        assert cached == result

    def test_second_call_loads_cache_and_does_not_hit_yahoo(self, mock_cache_manager):
        first = DataRetriever(use_cache=True)
        ticker = _ticker_with_info({"marketCap": 999})

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=ticker) as mock_ticker_class:
            first_result = first.get_market_cap("SPY")
        assert first_result == Decimal("999")
        mock_ticker_class.assert_called_once_with("SPY")

        second = DataRetriever(use_cache=True)
        with patch("algo_trading_engine.data_retriever.yf.Ticker") as mock_ticker_class:
            second_result = second.get_market_cap("SPY")

        assert second_result == Decimal("999")
        mock_ticker_class.assert_not_called()

    def test_use_cache_false_neither_reads_nor_writes(self, mock_cache_manager):
        cache_dir = mock_cache_manager / "market_cap"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / "SPY.pkl"
        with open(cache_file, "wb") as handle:
            pickle.dump(Decimal("1"), handle)

        retriever = DataRetriever(use_cache=False)
        ticker = _ticker_with_info({"marketCap": 2})

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=ticker) as mock_ticker_class:
            result = retriever.get_market_cap("SPY")

        assert result == Decimal("2")
        mock_ticker_class.assert_called_once_with("SPY")
        with open(cache_file, "rb") as handle:
            assert pickle.load(handle) == Decimal("1")

    @patch("algo_trading_engine._internal.util.retry.time.sleep")
    def test_rate_limit_retry_builds_new_ticker_then_succeeds(self, _sleep_mock, mock_cache_manager):
        ok_ticker = _ticker_with_info({"marketCap": 50})

        with patch(
            "algo_trading_engine.data_retriever.yf.Ticker",
            side_effect=[_RateLimitedTicker(), ok_ticker],
        ) as mock_ticker_class:
            retriever = DataRetriever(use_cache=True)
            result = retriever.get_market_cap("SPY")

        assert result == Decimal("50")
        assert mock_ticker_class.call_count == 2
        mock_ticker_class.assert_has_calls([call("SPY"), call("SPY")])

    def test_non_rate_limit_error_returns_none_and_does_not_write_cache(self, mock_cache_manager):
        retriever = DataRetriever(use_cache=True)

        with patch("algo_trading_engine.data_retriever.yf.Ticker", return_value=_BrokenTicker()):
            result = retriever.get_market_cap("SPY")

        assert result is None
        assert _market_cap_cache_files(mock_cache_manager) == []
