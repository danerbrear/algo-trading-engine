"""
Unit tests for Phase 2 OptionsHandler refactoring.

Tests the new caching infrastructure, migration utility, and helper classes.
"""

import pickle
import pytest
import tempfile
import shutil
from datetime import datetime, date, timedelta, time
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo
from polygon.rest.models import Agg
from algo_trading_engine.options_handler import OptionsHandler
from algo_trading_engine._internal.common.cache.options_cache_manager import OptionsCacheManager
from algo_trading_engine.options_helpers import OptionsRetrieverHelper
from algo_trading_engine.dto import OptionContractDTO, OptionBarDTO
from algo_trading_engine.vo import StrikePrice, ExpirationDate
from algo_trading_engine._internal.util.date_formats import DateFormats
from algo_trading_engine._internal.util.market_clock import market_now
from algo_trading_engine.enums import OptionType, StrategyType


class TestOptionsCacheManager:
    """Test cases for OptionsCacheManager."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def cache_manager(self, temp_dir):
        """Create cache manager with temporary directory."""
        return OptionsCacheManager(temp_dir)

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        future_date = date.today() + timedelta(days=30)
        return [
            OptionContractDTO(
                ticker="O:SPY211119C00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
            OptionContractDTO(
                ticker="O:SPY211119P00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.PUT,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
            OptionContractDTO(
                ticker="O:SPY211119C00046000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("460.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
        ]

    @pytest.fixture
    def sample_bar(self):
        """Create sample bar for testing."""
        return OptionBarDTO(
            ticker="O:SPY211119C00045000",
            timestamp=datetime(2021, 11, 19, 16, 0, 0),
            open_price=Decimal("5.50"),
            high_price=Decimal("5.75"),
            low_price=Decimal("5.25"),
            close_price=Decimal("5.60"),
            volume=1000,
            volume_weighted_avg_price=Decimal("5.55"),
            number_of_transactions=50,
            adjusted=True,
        )

    def test_cache_paths(self, cache_manager):
        """Test cache path generation."""
        test_date = date(2021, 11, 19)
        contracts_path = cache_manager.get_contracts_cache_path("SPY", test_date)
        expected_contracts = Path(cache_manager.base_dir) / "options" / "SPY" / "2021-11-19" / "contracts.pkl"
        assert contracts_path == expected_contracts
        bars_path = cache_manager.get_bars_cache_path("SPY", test_date, "O:SPY211119C00045000")
        expected_bars = (
            Path(cache_manager.base_dir)
            / "options"
            / "SPY"
            / "2021-11-19"
            / "bars"
            / "daily"
            / "SPY211119C00045000.pkl"
        )
        assert bars_path == expected_bars

    def test_bar_cache_paths_interval_dirs_match_stocks(self, cache_manager):
        """Bar cache interval dirs (daily, hourly, minute) match stocks; hourly/minute include time in filename."""
        test_date = date(2021, 11, 19)
        dt_930 = datetime(2021, 11, 19, 9, 30)
        ticker = "O:SPY211119C00045000"
        base = Path(cache_manager.base_dir) / "options" / "SPY" / "2021-11-19" / "bars"
        assert (
            cache_manager.get_bars_cache_path("SPY", test_date, ticker, "day")
            == base / "daily" / "SPY211119C00045000.pkl"
        )
        assert (
            cache_manager.get_bars_cache_path("SPY", dt_930, ticker, "hour")
            == base / "hourly" / "SPY211119C00045000_0930.pkl"
        )
        assert (
            cache_manager.get_bars_cache_path("SPY", dt_930, ticker, "minute")
            == base / "minute" / "SPY211119C00045000_0930.pkl"
        )

    def test_save_and_load_daily_bar(self, cache_manager, sample_bar):
        """Daily bar save/load uses daily/ subdir (default timespan)."""
        test_date = date(2021, 11, 19)
        ticker = "O:SPY211119C00045000"
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar, timespan="day")
        loaded = cache_manager.load_bar("SPY", test_date, ticker, timespan="day")
        assert loaded is not None
        assert loaded.close_price == Decimal("5.60")
        assert cache_manager.get_bars_cache_path("SPY", test_date, ticker, "day").exists()

    def test_save_and_load_hourly_bar(self, cache_manager, sample_bar):
        """Hourly bar save/load uses only :30; bar with timestamp 16:00 is stored at 15:30, load with 16:00 fetches it."""
        test_date = date(2021, 11, 19)
        dt_16 = datetime(2021, 11, 19, 16, 0)
        ticker = "O:SPY211119C00045000"
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar, timespan="hour")
        loaded = cache_manager.load_bar("SPY", dt_16, ticker, timespan="hour")
        assert loaded is not None
        assert loaded.close_price == Decimal("5.60")
        assert cache_manager.get_bars_cache_path("SPY", dt_16, ticker, "hour").exists()
        assert cache_manager.bar_exists("SPY", dt_16, ticker, timespan="hour")
        assert cache_manager.get_cached_bars_count("SPY", test_date, timespan="hour") == 1

    def test_hourly_bar_save_and_fetch_with_half_hour_datetime(self, cache_manager):
        """Backtest at 10:30 can save and fetch hourly bar for 10:00-11:00; on_new_date always uses :30."""
        bar_10_11 = OptionBarDTO(
            ticker="O:SPY211119C00045000",
            timestamp=datetime(2026, 2, 27, 10, 0, 0),
            open_price=Decimal("4.00"),
            high_price=Decimal("4.50"),
            low_price=Decimal("3.80"),
            close_price=Decimal("4.25"),
            volume=200,
            volume_weighted_avg_price=Decimal("4.20"),
            number_of_transactions=20,
            adjusted=True,
        )
        ticker = "O:SPY211119C00045000"
        save_dt = datetime(2026, 2, 27, 10, 30, 0)
        cache_manager.save_bar("SPY", save_dt, ticker, bar_10_11, timespan="hour")
        loaded = cache_manager.load_bar("SPY", datetime(2026, 2, 27, 10, 30, 0), ticker, timespan="hour")
        assert loaded is not None
        assert loaded.close_price == Decimal("4.25")
        assert cache_manager.bar_exists("SPY", datetime(2026, 2, 27, 10, 30, 0), ticker, timespan="hour")

    def test_hourly_bar_uses_only_half_hour_marker(self, cache_manager):
        """Hourly cache uses only :30 markers. 10:37 and 11:02 both map to 10:30 (last :30 that has happened)."""
        test_date = date(2021, 11, 19)
        ticker = "O:SPY211119C00045000"
        bar_1030 = OptionBarDTO(
            ticker=ticker,
            timestamp=datetime(2021, 11, 19, 10, 35, 0),
            open_price=Decimal("4.50"),
            high_price=Decimal("4.60"),
            low_price=Decimal("4.40"),
            close_price=Decimal("4.55"),
            volume=150,
            volume_weighted_avg_price=Decimal("4.52"),
            number_of_transactions=25,
            adjusted=True,
        )
        cache_manager.save_bar("SPY", test_date, ticker, bar_1030, timespan="hour")
        loaded_1037 = cache_manager.load_bar("SPY", datetime(2021, 11, 19, 10, 37), ticker, timespan="hour")
        loaded_1102 = cache_manager.load_bar("SPY", datetime(2021, 11, 19, 11, 2), ticker, timespan="hour")
        assert loaded_1037 is not None and loaded_1037.close_price == Decimal("4.55")
        assert loaded_1102 is not None and loaded_1102.close_price == Decimal("4.55")
        path_1037 = cache_manager.get_bars_cache_path("SPY", datetime(2021, 11, 19, 10, 37), ticker, "hour")
        path_1102 = cache_manager.get_bars_cache_path("SPY", datetime(2021, 11, 19, 11, 2), ticker, "hour")
        path_1030 = cache_manager.get_bars_cache_path("SPY", datetime(2021, 11, 19, 10, 30), ticker, "hour")
        assert path_1037 == path_1102 == path_1030

    def test_daily_and_hourly_bars_do_not_collide(self, cache_manager, sample_bar):
        """Same ticker/date can have both daily and hourly bars; hourly bars keyed by time (9:30 vs 10:30)."""
        test_date = date(2021, 11, 19)
        ticker = "O:SPY211119C00045000"
        hourly_bar_10 = OptionBarDTO(
            ticker=ticker,
            timestamp=datetime(2021, 11, 19, 10, 0, 0),
            open_price=Decimal("4.00"),
            high_price=Decimal("4.50"),
            low_price=Decimal("3.80"),
            close_price=Decimal("4.25"),
            volume=200,
            volume_weighted_avg_price=Decimal("4.20"),
            number_of_transactions=20,
            adjusted=True,
        )
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar, timespan="day")
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar, timespan="hour")
        cache_manager.save_bar("SPY", test_date, ticker, hourly_bar_10, timespan="hour")
        daily_loaded = cache_manager.load_bar("SPY", test_date, ticker, timespan="day")
        hourly_16 = cache_manager.load_bar("SPY", datetime(2021, 11, 19, 16, 0), ticker, timespan="hour")
        hourly_10 = cache_manager.load_bar("SPY", datetime(2021, 11, 19, 10, 0), ticker, timespan="hour")
        assert daily_loaded is not None and daily_loaded.close_price == Decimal("5.60")
        assert hourly_16 is not None and hourly_16.close_price == Decimal("5.60")
        assert hourly_10 is not None and hourly_10.close_price == Decimal("4.25")
        assert cache_manager.get_cached_bars_count("SPY", test_date, timespan="day") == 1
        assert cache_manager.get_cached_bars_count("SPY", test_date, timespan="hour") == 2

    def test_save_and_load_contracts(self, cache_manager, sample_contracts):
        """Test saving and loading contracts."""
        test_date = date(2021, 11, 19)
        cache_manager.save_contracts("SPY", test_date, sample_contracts)
        loaded_contracts = cache_manager.load_contracts("SPY", test_date)
        assert loaded_contracts is not None
        assert len(loaded_contracts) == 3
        assert loaded_contracts[0].ticker == "O:SPY211119C00045000"
        assert loaded_contracts[1].ticker == "O:SPY211119P00045000"

    def test_save_and_load_bar(self, cache_manager, sample_bar):
        """Test saving and loading bar data."""
        test_date = date(2021, 11, 19)
        ticker = "O:SPY211119C00045000"
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar)
        loaded_bar = cache_manager.load_bar("SPY", test_date, ticker)
        assert loaded_bar is not None
        assert loaded_bar.ticker == ticker
        assert loaded_bar.close_price == Decimal("5.60")
        assert loaded_bar.volume == 1000

    def test_saved_contracts_contain_no_class_references(self, cache_manager, sample_contracts):
        """The contracts pickle must hold only builtins so moving a class never breaks the cache."""

        class _NoClassUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                raise AssertionError(f"contracts cache references {module}.{name}")

        test_date = date(2021, 11, 19)
        cache_manager.save_contracts("SPY", test_date, sample_contracts)
        with open(cache_manager.get_contracts_cache_path("SPY", test_date), "rb") as f:
            records = _NoClassUnpickler(f).load()
        assert records[0]["contract_type"] == "call"
        assert records[1]["contract_type"] == "put"

    def test_load_nonexistent_contracts(self, cache_manager):
        """Test loading non-existent contracts."""
        test_date = date(2021, 11, 19)
        contracts = cache_manager.load_contracts("SPY", test_date)
        assert contracts is None

    def test_load_nonexistent_bar(self, cache_manager):
        """Test loading non-existent bar."""
        test_date = date(2021, 11, 19)
        bar = cache_manager.load_bar("SPY", test_date, "O:SPY211119C00045000")
        assert bar is None

    def test_contract_exists(self, cache_manager, sample_contracts):
        """Test contract existence check."""
        test_date = date(2021, 11, 19)
        assert not cache_manager.contract_exists("SPY", test_date, "O:SPY211119C00045000")
        cache_manager.save_contracts("SPY", test_date, sample_contracts)
        assert cache_manager.contract_exists("SPY", test_date, "O:SPY211119C00045000")
        assert cache_manager.contract_exists("SPY", test_date, "O:SPY211119P00045000")
        assert cache_manager.contract_exists("SPY", test_date, "O:SPY211119C00046000")

    def test_bar_exists(self, cache_manager, sample_bar):
        """Test bar existence check."""
        test_date = date(2021, 11, 19)
        ticker = "O:SPY211119C00045000"
        assert not cache_manager.bar_exists("SPY", test_date, ticker)
        cache_manager.save_bar("SPY", test_date, ticker, sample_bar)
        assert cache_manager.bar_exists("SPY", test_date, ticker)

    def test_get_cached_counts(self, cache_manager, sample_contracts, sample_bar):
        """Test getting cached counts."""
        test_date = date(2021, 11, 19)
        assert cache_manager.get_cached_contracts_count("SPY", test_date) == 0
        assert cache_manager.get_cached_bars_count("SPY", test_date) == 0
        cache_manager.save_contracts("SPY", test_date, sample_contracts)
        assert cache_manager.get_cached_contracts_count("SPY", test_date) == 3
        cache_manager.save_bar("SPY", test_date, "O:SPY211119C00045000", sample_bar)
        assert cache_manager.get_cached_bars_count("SPY", test_date) == 1

    def test_list_available_dates(self, cache_manager, sample_contracts):
        """Test listing available dates."""
        dates = cache_manager.list_available_dates("SPY")
        assert dates == []
        date1 = date(2021, 11, 19)
        date2 = date(2021, 11, 20)
        cache_manager.save_contracts("SPY", date1, sample_contracts)
        cache_manager.save_contracts("SPY", date2, sample_contracts)
        dates = cache_manager.list_available_dates("SPY")
        assert len(dates) == 2
        assert date1 in dates
        assert date2 in dates
        assert dates == sorted(dates)


class TestOptionsHandler:
    """Test cases for refactored OptionsHandler."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def options_handler(self, temp_dir):
        """Create options handler with temporary directory."""
        return OptionsHandler(cache_dir=temp_dir)

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        future_date = date.today() + timedelta(days=30)
        return [
            OptionContractDTO(
                ticker="O:SPY211119C00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            )
        ]

    def test_initialization(self, temp_dir):
        """Test OptionsHandler initialization."""
        handler = OptionsHandler(cache_dir=temp_dir)
        assert handler.cache_manager.base_dir == Path(temp_dir)

    def test_initialization_without_api_key(self, temp_dir):
        """Test initialization without API key raises error."""
        import os

        original_key = os.environ.get("POLYGON_API_KEY")
        if "POLYGON_API_KEY" in os.environ:
            del os.environ["POLYGON_API_KEY"]
        try:
            with pytest.raises(ValueError, match="Polygon.io API key is required"):
                OptionsHandler(api_key=None, cache_dir=temp_dir)
        finally:
            if original_key:
                os.environ["POLYGON_API_KEY"] = original_key

    @patch.object(OptionsHandler, "_fetch_contracts_from_api")
    def test_get_contract_list_for_date_empty(self, mock_fetch, options_handler):
        """Test getting contract list when no cached data exists."""
        test_date = datetime(2021, 11, 19)
        mock_fetch.return_value = []
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert contracts == []

    def test_get_contract_list_for_date_with_data(self, options_handler, sample_contracts):
        """Test getting contract list with cached data."""
        test_date = datetime(2021, 11, 19)
        options_handler._cache_contracts("SPY", test_date, sample_contracts)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts) == 1
        assert contracts[0].ticker == "O:SPY211119C00045000"

    def test_get_option_bar_empty(self, options_handler, sample_contracts):
        """Test getting option bar when no cached data exists."""
        test_date = datetime(2021, 11, 19)
        contract = sample_contracts[0]
        bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
        assert bar is None

    def test_cache_stats(self, options_handler, sample_contracts):
        """Test getting cache statistics."""
        test_date = datetime(2021, 11, 19)
        stats = options_handler._get_cache_stats("SPY", test_date)
        assert stats["contracts_count"] == 0
        assert stats["bars_count"] == 0
        options_handler._cache_contracts("SPY", test_date, sample_contracts)
        stats = options_handler._get_cache_stats("SPY", test_date)
        assert stats["contracts_count"] == 1
        assert stats["bars_count"] == 0

    def test_private_method_enforcement(self, options_handler):
        """Test that private methods can be accessed during testing but are blocked in production."""
        test_date = datetime(2021, 11, 19)
        try:
            options_handler._cache_contracts("SPY", test_date, [])
            options_handler._cache_bar("SPY", test_date, "test_ticker", None)
            options_handler._get_cache_stats("SPY", test_date)
            print("✅ Private methods accessible during testing (as expected)")
        except AttributeError as e:
            pytest.fail(f"Private methods should be accessible during testing: {e}")


class TestOptionsRetrieverHelper:
    """Test cases for OptionsRetrieverHelper."""

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        future_date = date.today() + timedelta(days=30)
        return [
            OptionContractDTO(
                ticker="O:SPY211119C00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
            OptionContractDTO(
                ticker="O:SPY211119P00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.PUT,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
            OptionContractDTO(
                ticker="O:SPY211119C00046000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("460")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
        ]

    def test_filter_contracts_by_strike(self, sample_contracts):
        """Test filtering contracts by strike."""
        filtered = OptionsRetrieverHelper.filter_contracts_by_strike(sample_contracts, 450.0, 5.0)
        assert len(filtered) == 2
        filtered = OptionsRetrieverHelper.filter_contracts_by_strike(sample_contracts, 450.0, 0.1)
        assert len(filtered) == 2

    def test_find_atm_contracts(self, sample_contracts):
        """Test finding ATM contracts."""
        call_contract, put_contract = OptionsRetrieverHelper.find_atm_contracts(sample_contracts, 450.0)
        assert call_contract is not None
        assert put_contract is not None
        assert call_contract.contract_type == OptionType.CALL
        assert put_contract.contract_type == OptionType.PUT
        assert call_contract.strike_price.value == Decimal("450.0")
        assert put_contract.strike_price.value == Decimal("450.0")

    def test_find_itm_contracts(self, sample_contracts):
        """Test finding ITM contracts."""
        itm_contracts = OptionsRetrieverHelper.find_itm_contracts(sample_contracts, 455.0)
        assert len(itm_contracts) == 1
        assert itm_contracts[0].ticker == "O:SPY211119C00045000"

    def test_find_otm_contracts(self, sample_contracts):
        """Test finding OTM contracts."""
        otm_contracts = OptionsRetrieverHelper.find_otm_contracts(sample_contracts, 455.0)
        assert len(otm_contracts) == 2
        tickers = [c.ticker for c in otm_contracts]
        assert "O:SPY211119P00045000" in tickers
        assert "O:SPY211119C00046000" in tickers

    def test_sort_contracts_by_strike(self, sample_contracts):
        """Test sorting contracts by strike."""
        sorted_asc = OptionsRetrieverHelper.sort_contracts_by_strike(sample_contracts, True)
        sorted_desc = OptionsRetrieverHelper.sort_contracts_by_strike(sample_contracts, False)
        assert sorted_asc[0].strike_price.value == Decimal("450.0")
        assert sorted_asc[-1].strike_price.value == Decimal("460.0")
        assert sorted_desc[0].strike_price.value == Decimal("460.0")
        assert sorted_desc[-1].strike_price.value == Decimal("450.0")

    def test_find_closest_strike_contract(self, sample_contracts):
        """Test finding closest strike contract."""
        closest = OptionsRetrieverHelper.find_closest_strike_contract(sample_contracts, 455.0)
        assert closest is not None
        assert closest.strike_price.value == Decimal("450.0")
        closest = OptionsRetrieverHelper.find_closest_strike_contract(sample_contracts, 465.0)
        assert closest is not None
        assert closest.strike_price.value == Decimal("460.0")

    def test_find_closest_strike_contract_empty(self):
        """Test finding closest strike with empty list."""
        closest = OptionsRetrieverHelper.find_closest_strike_contract([], 450.0)
        assert closest is None

    def test_calculate_contract_statistics(self, sample_contracts):
        """Test calculating contract statistics."""
        stats = OptionsRetrieverHelper.calculate_contract_statistics(sample_contracts)
        assert stats["total_contracts"] == 3
        assert stats["calls"] == 2
        assert stats["puts"] == 1
        assert stats["unique_strikes"] == 2
        assert stats["unique_expirations"] == 1
        assert stats["strike_range"] == (450.0, 460.0)

    def test_calculate_contract_statistics_empty(self):
        """Test calculating statistics for empty list."""
        stats = OptionsRetrieverHelper.calculate_contract_statistics([])
        assert stats["total_contracts"] == 0
        assert stats["calls"] == 0
        assert stats["puts"] == 0
        assert stats["unique_strikes"] == 0
        assert stats["unique_expirations"] == 0
        assert stats["strike_range"] is None

    def test_validate_contract_data(self, sample_contracts):
        """Test contract data validation."""
        valid_contract = sample_contracts[0]
        issues = OptionsRetrieverHelper.validate_contract_data(valid_contract)
        assert len(issues) == 0
        from unittest.mock import Mock

        invalid_contract = Mock()
        invalid_contract.ticker = "INVALID_TICKER"
        invalid_contract.underlying_ticker = "SPY"
        invalid_contract.contract_type = OptionType.CALL
        invalid_contract.strike_price = Mock()
        invalid_contract.strike_price.value = 450.0
        invalid_contract.expiration_date = Mock()
        invalid_contract.expiration_date.date = date.today() + timedelta(days=30)
        invalid_contract.shares_per_contract = 100
        issues = OptionsRetrieverHelper.validate_contract_data(invalid_contract)
        assert len(issues) > 0
        assert any(("Invalid ticker format" in issue for issue in issues))


"\nIntegration tests for Phase 3 OptionsHandler implementation.\n\nThis module tests the complete API functionality including:\n- Contract fetching from API and cache\n- Bar data fetching from API and cache\n- Error handling and retry logic\n- Rate limiting through APIRetryHandler\n- Filtering capabilities\n"
import pytest
import tempfile
import shutil
from datetime import datetime, date, timedelta, time
from decimal import Decimal
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from algo_trading_engine.options_handler import OptionsHandler
from algo_trading_engine._internal.common.cache.options_cache_manager import OptionsCacheManager
from algo_trading_engine.dto import OptionContractDTO, OptionBarDTO, StrikeRangeDTO, ExpirationRangeDTO
from algo_trading_engine.vo import StrikePrice, ExpirationDate
from algo_trading_engine.enums import OptionType


class TestOptionsHandlerPhase3:
    """Integration tests for Phase 3 OptionsHandler API."""

    @pytest.fixture(autouse=True)
    def mock_api_calls(self, request):
        """Automatically mock all API calls to prevent slow network calls.

        Skips mocking for tests that explicitly test API behavior.
        """
        test_name = request.node.name
        skip_mocking = any(
            [
                "from_api" in test_name,
                "rate_limiting" in test_name,
                "caching_behavior" in test_name,
                "additive_caching" in test_name,
            ]
        )
        if skip_mocking:
            yield
            return
        with (
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_bar_from_api", return_value=None),
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_contracts_from_api", return_value=[]),
        ):
            yield

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def options_handler(self, temp_dir):
        """Create OptionsHandler with temporary directory."""
        return OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_free_tier=True)

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        future_date = date(2025, 9, 29)
        return [
            OptionContractDTO(
                ticker="O:SPY250929C00600000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("600")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
            OptionContractDTO(
                ticker="O:SPY250929P00600000",
                underlying_ticker="SPY",
                contract_type=OptionType.PUT,
                strike_price=StrikePrice(Decimal("600")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            ),
        ]

    @pytest.fixture
    def sample_bar(self):
        """Create sample bar data for testing."""
        return OptionBarDTO(
            ticker="O:SPY250929C00600000",
            timestamp=datetime.now(),
            open_price=Decimal("10.50"),
            high_price=Decimal("11.00"),
            low_price=Decimal("10.25"),
            close_price=Decimal("10.75"),
            volume=1000,
            volume_weighted_avg_price=Decimal("10.60"),
            number_of_transactions=50,
            adjusted=True,
        )

    def test_get_contract_list_for_date_from_cache(self, options_handler, sample_contracts):
        """Test getting contracts from cache."""
        test_date = datetime(2021, 11, 19)
        options_handler._cache_contracts("SPY", test_date, sample_contracts)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts) == 2
        assert contracts[0].ticker == "O:SPY250929C00600000"
        assert contracts[1].ticker == "O:SPY250929P00600000"

    @patch("polygon.RESTClient")
    def test_get_contract_list_for_date_from_api(self, mock_rest_client, options_handler):
        """Test getting contracts from API when not in cache."""
        test_date = datetime(2021, 11, 19)
        mock_response = [
            {
                "ticker": "O:SPY250929C00600000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 600.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            }
        ]
        mock_client = Mock()
        mock_client.reference_options_contracts.return_value = mock_response
        mock_rest_client.return_value = mock_client
        options_handler.client = mock_client
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts) == 1
        assert contracts[0].ticker == "O:SPY250929C00600000"
        assert contracts[0].contract_type == OptionType.CALL
        options_handler.api_retry_handler.fetch_with_retry.assert_called_once()

    @patch("polygon.RESTClient")
    def test_get_option_bar_from_api(self, mock_rest_client, options_handler, sample_contracts):
        """Test getting bar data from API when not in cache."""
        test_date = datetime(2021, 11, 19)
        contract = sample_contracts[0]
        mock_bar_data = [
            {"o": 10.5, "h": 11.0, "l": 10.25, "c": 10.75, "v": 1000, "vw": 10.6, "n": 50, "t": 1637366400000}
        ]
        mock_client = Mock()
        mock_client.get_aggs.return_value = mock_bar_data
        mock_rest_client.return_value = mock_client
        options_handler.client = mock_client
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_bar_data)
        bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
        assert bar is not None
        assert bar.ticker == contract.ticker
        assert bar.close_price == Decimal("10.75")
        assert bar.volume == 1000
        options_handler.api_retry_handler.fetch_with_retry.assert_called_once()

    def test_fetch_bar_from_api_hourly_returns_none_when_target_hour_absent(self, options_handler, sample_contracts):
        """Do not substitute another hour's bar when the requested hour aggregate is missing."""
        contract = sample_contracts[0]
        et = ZoneInfo("America/New_York")
        dt = datetime(2021, 11, 19, 15, 30, 0)
        ten_am = datetime(2021, 11, 19, 10, 0, 0, tzinfo=et)
        wrong_ts = int(ten_am.timestamp() * 1000)
        mock_bar_data = [{"o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 100, "t": wrong_ts}]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_bar_data)
        result = options_handler._fetch_bar_from_api(contract.ticker, dt, 1, "hour")
        assert result is None

    def test_fetch_bar_from_api_hourly_requests_eastern_session_and_returns_eastern_timestamp(
        self, options_handler, sample_contracts
    ):
        """The request window and the returned timestamp are US/Eastern regardless of the system tz."""
        contract = sample_contracts[0]
        et = ZoneInfo("America/New_York")

        def epoch_ms(hour: int, minute: int = 0) -> int:
            return int(datetime(2021, 11, 19, hour, minute, tzinfo=et).timestamp() * 1000)

        aggs = [Agg.from_dict({"o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 100, "vw": 1.0, "t": epoch_ms(15), "n": 1})]
        options_handler.client = Mock()
        options_handler.client.get_aggs.return_value = aggs
        options_handler.api_retry_handler.fetch_with_retry = lambda fetch, _message: fetch()

        result = options_handler._fetch_bar_from_api(contract.ticker, datetime(2021, 11, 19, 15, 30, 0), 1, "hour")

        request = options_handler.client.get_aggs.call_args.kwargs
        assert request["from_"] == epoch_ms(9, 30)
        assert request["to"] == epoch_ms(16)
        assert result is not None
        assert result.timestamp == datetime(2021, 11, 19, 15, 0, 0)
        assert result.timestamp.tzinfo is None

    def test_fetch_bar_from_api_hourly_rejects_tz_aware_request(self, options_handler, sample_contracts):
        """A tz-aware request time breaks the naive US/Eastern convention and is not sent to the API."""
        options_handler.client = Mock()
        options_handler.api_retry_handler.fetch_with_retry = lambda fetch, _message: fetch()
        aware = datetime(2021, 11, 19, 15, 30, 0, tzinfo=ZoneInfo("America/Chicago"))

        result = options_handler._fetch_bar_from_api(sample_contracts[0].ticker, aware, 1, "hour")

        assert result is None
        options_handler.client.get_aggs.assert_not_called()

    def test_convert_api_bar_to_dto_stamps_daily_bar_with_eastern_session_date(self, options_handler):
        """Polygon stamps a daily bar at midnight ET; the DTO keeps that session date in any system tz."""
        midnight_et = datetime(2021, 11, 19, tzinfo=ZoneInfo("America/New_York"))
        bar_data = {"o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 100, "t": int(midnight_et.timestamp() * 1000)}

        bar = options_handler._convert_api_bar_to_dto("O:SPY211119C00045000", bar_data, date(2021, 11, 19))

        assert bar is not None
        assert bar.timestamp == datetime(2021, 11, 19)
        assert bar.timestamp.tzinfo is None

    def test_get_options_chain_integration(self, options_handler, sample_contracts, sample_bar):
        """Test complete options chain integration."""
        test_date = datetime(2021, 11, 19)
        current_price = 600.0
        options_handler._cache_contracts("SPY", test_date, sample_contracts)
        options_handler._cache_bar("SPY", test_date, sample_contracts[0].ticker, sample_bar)
        with patch.object(
            options_handler.cache_manager,
            "load_bar",
            side_effect=lambda s, d, t, timespan="day", bar_time=None: (
                sample_bar if t == sample_contracts[0].ticker else None
            ),
        ):
            chain = options_handler.get_options_chain("SPY", test_date, current_price)
            assert chain.underlying_symbol == "SPY"
            assert chain.current_price == Decimal(str(current_price))
            assert chain.date == test_date.date()
            assert len(chain.contracts) == 2
            assert len(chain.bars) == 1
            assert sample_contracts[0].ticker in chain.bars

    def test_error_handling_api_failure(self, options_handler):
        """Test error handling when API fails."""
        test_date = datetime(2021, 11, 19)
        options_handler.api_retry_handler.fetch_with_retry = Mock(side_effect=Exception("API Error"))
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert contracts == []

    def test_error_handling_invalid_contract_data(self, options_handler):
        """Test error handling with invalid contract data."""
        test_date = datetime(2021, 11, 19)
        mock_response = Mock()
        mock_response.results = [{"ticker": "INVALID", "underlying_ticker": "SPY"}]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert contracts == []

    def test_error_handling_invalid_bar_data(self, options_handler, sample_contracts):
        """Test error handling with invalid bar data."""
        test_date = datetime(2021, 11, 19)
        contract = sample_contracts[0]
        mock_response = Mock()
        mock_response.results = [{"o": 10.5, "h": 11.0, "l": 10.25, "v": 1000}]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
        assert bar is None

    def test_rate_limiting_integration(self, options_handler):
        """Test that rate limiting is properly integrated."""
        test_date = datetime(2021, 11, 19)
        mock_fetch_with_retry = Mock(return_value=Mock(results=[]))
        options_handler.api_retry_handler.fetch_with_retry = mock_fetch_with_retry
        options_handler.get_contract_list_for_date("SPY", test_date)
        mock_fetch_with_retry.assert_called_once()

    def test_caching_behavior(self, options_handler):
        """Test that data is properly cached after API calls."""
        test_date = datetime(2021, 11, 19)
        mock_response = [
            {
                "ticker": "O:SPY250929C00600000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 600.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            }
        ]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        contracts1 = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts1) == 1
        options_handler.api_retry_handler.fetch_with_retry.reset_mock()
        contracts2 = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts2) == 1
        assert contracts1[0].ticker == contracts2[0].ticker
        options_handler.api_retry_handler.fetch_with_retry.assert_not_called()

    def test_private_method_enforcement_still_works(self, options_handler):
        """Test that private method enforcement still works in Phase 3."""
        test_date = datetime(2021, 11, 19)
        try:
            options_handler._cache_contracts("SPY", test_date, [])
            options_handler._cache_bar("SPY", test_date, "test_ticker", None)
            options_handler._get_cache_stats("SPY", test_date)
            print("✅ Private methods accessible during testing (as expected)")
        except AttributeError as e:
            pytest.fail(f"Private methods should be accessible during testing: {e}")

    def test_additive_caching_logic(self, options_handler):
        """Test that additive caching works correctly when cached contracts don't satisfy criteria."""
        test_date = datetime(2021, 11, 19)
        limited_cached_contracts = [
            OptionContractDTO(
                ticker="O:SPY250929C00600000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("600")),
                expiration_date=ExpirationDate(date(2025, 9, 29)),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            )
        ]
        options_handler._cache_contracts("SPY", test_date, limited_cached_contracts)
        strike_range = StrikeRangeDTO(min_strike=StrikePrice(Decimal("400")), max_strike=StrikePrice(Decimal("500")))
        mock_response = [
            {
                "ticker": "O:SPY250929C00450000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 450.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            }
        ]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date, strike_range=strike_range)
        assert len(contracts) == 1
        assert contracts[0].ticker == "O:SPY250929C00450000"
        assert contracts[0].strike_price.value == 450.0
        options_handler.api_retry_handler.fetch_with_retry.assert_called_once()
        cached_contracts = options_handler.cache_manager.load_contracts("SPY", test_date.date())
        assert len(cached_contracts) == 2
        tickers = {c.ticker for c in cached_contracts}
        assert "O:SPY250929C00600000" in tickers
        assert "O:SPY250929C00450000" in tickers

    def test_additive_caching_with_no_filters(self, options_handler, sample_contracts):
        """Test that additive caching doesn't trigger when no filters are specified."""
        test_date = datetime(2021, 11, 19)
        options_handler._cache_contracts("SPY", test_date, sample_contracts)
        mock_response = Mock()
        mock_response.results = []
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        contracts = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts) == 2
        assert contracts == sample_contracts
        options_handler.api_retry_handler.fetch_with_retry.assert_not_called()

    def test_additive_caching_duplicate_handling(self, options_handler):
        """Test that additive caching properly handles duplicate contracts."""
        test_date = datetime(2021, 11, 19)
        cached_contracts = [
            OptionContractDTO(
                ticker="O:SPY250929C00600000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("600")),
                expiration_date=ExpirationDate(date(2025, 9, 29)),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            )
        ]
        options_handler._cache_contracts("SPY", test_date, cached_contracts)
        mock_response = [
            {
                "ticker": "O:SPY250929C00600000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 600.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            },
            {
                "ticker": "O:SPY250929C00450000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 450.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            },
            {
                "ticker": "O:SPY250929C00460000",
                "underlying_ticker": "SPY",
                "contract_type": "call",
                "strike_price": 460.0,
                "expiration_date": "2025-09-29",
                "exercise_style": "american",
                "shares_per_contract": 100,
                "primary_exchange": "BATO",
                "cfi": "OCASPS",
                "additional_underlyings": None,
            },
        ]
        options_handler.api_retry_handler.fetch_with_retry = Mock(return_value=mock_response)
        strike_range = StrikeRangeDTO(min_strike=StrikePrice(Decimal("440")), max_strike=StrikePrice(Decimal("470")))
        contracts = options_handler.get_contract_list_for_date("SPY", test_date, strike_range=strike_range)
        assert len(contracts) == 2
        tickers = {c.ticker for c in contracts}
        assert "O:SPY250929C00450000" in tickers
        assert "O:SPY250929C00460000" in tickers
        assert "O:SPY250929C00600000" not in tickers
        cached_contracts_after = options_handler.cache_manager.load_contracts("SPY", test_date.date())
        assert len(cached_contracts_after) == 3
        all_tickers = {c.ticker for c in cached_contracts_after}
        assert "O:SPY250929C00600000" in all_tickers
        assert "O:SPY250929C00450000" in all_tickers
        assert "O:SPY250929C00460000" in all_tickers


"\nSimple validation tests for Phase 5 OptionsHandler.\n\nThis module provides basic validation tests to ensure the core functionality works:\n- Basic API functionality\n- Error handling\n- Performance basics\n"
import pytest
import os
import tempfile
import shutil
from datetime import datetime, date, timedelta, time
from decimal import Decimal
from typing import cast
from unittest.mock import Mock, patch
from algo_trading_engine.options_handler import OptionsHandler
from algo_trading_engine.dto import OptionContractDTO, OptionBarDTO, StrikeRangeDTO, ExpirationRangeDTO
from algo_trading_engine.vo import StrikePrice, ExpirationDate
from algo_trading_engine.enums import OptionType


class TestOptionsHandlerPhase5Simple:
    """Simple validation tests for Phase 5 OptionsHandler."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def options_handler(self, temp_dir):
        """Create OptionsHandler with temporary directory."""
        return OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_free_tier=True)

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        contracts = []
        today = date.today()
        expirations = [
            (today + timedelta(days=10)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=15)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=20)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=40)).strftime(DateFormats.EXPIRATION),
        ]
        strikes = [580.0, 585.0, 590.0, 595.0, 600.0, 605.0, 610.0, 615.0, 620.0]
        for exp_str in expirations:
            for strike in strikes:
                call_ticker = f"O:SPY250115C{int(strike * 1000):08d}"
                call_contract = OptionContractDTO(
                    ticker=call_ticker,
                    underlying_ticker="SPY",
                    contract_type=OptionType.CALL,
                    strike_price=StrikePrice(Decimal(str(strike))),
                    expiration_date=ExpirationDate(datetime.strptime(exp_str, DateFormats.EXPIRATION).date()),
                    exercise_style="american",
                    shares_per_contract=100,
                    primary_exchange="BATO",
                    cfi="OCASPS",
                )
                contracts.append(call_contract)
                put_ticker = f"O:SPY250115P{int(strike * 1000):08d}"
                put_contract = OptionContractDTO(
                    ticker=put_ticker,
                    underlying_ticker="SPY",
                    contract_type=OptionType.PUT,
                    strike_price=StrikePrice(Decimal(str(strike))),
                    expiration_date=ExpirationDate(datetime.strptime(exp_str, DateFormats.EXPIRATION).date()),
                    exercise_style="american",
                    shares_per_contract=100,
                    primary_exchange="BATO",
                    cfi="OCASPS",
                )
                contracts.append(put_contract)
        return contracts

    def test_basic_initialization(self, temp_dir):
        """Test basic initialization."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir)
        assert handler.api_key == "test_key"
        assert handler.cache_manager is not None

    def test_get_contract_list_for_date_with_cache(self, options_handler, sample_contracts):
        """Test getting contracts from cache."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts) == len(sample_contracts)
            assert all((isinstance(c, OptionContractDTO) for c in contracts))

    def test_get_contract_list_for_date_with_strike_filter(self, options_handler, sample_contracts):
        """Test getting contracts with strike filter."""
        test_date = datetime.now()
        strike_range = StrikeRangeDTO(
            min_strike=StrikePrice(Decimal("590.0")), max_strike=StrikePrice(Decimal("610.0"))
        )
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date, strike_range=strike_range)
            assert len(contracts) > 0
            assert all((590.0 <= float(c.strike_price.value) <= 610.0 for c in contracts))

    def test_get_contract_list_for_date_with_expiration_filter(self, options_handler, sample_contracts):
        """Test getting contracts with expiration filter."""
        test_date = datetime.now()
        expiration_range = ExpirationRangeDTO(min_days=1, max_days=45)
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date, expiration_range=expiration_range)
            assert len(contracts) > 0
            assert all((isinstance(c, OptionContractDTO) for c in contracts))

    def test_get_option_bar_from_cache(self, options_handler, sample_contracts):
        """Test getting option bar from cache."""
        test_date = datetime.now()
        contract = sample_contracts[0]
        sample_bar = OptionBarDTO(
            ticker=contract.ticker,
            timestamp=datetime(2025, 12, 10, 16, 0, 0),
            open_price=Decimal("2.50"),
            high_price=Decimal("2.75"),
            low_price=Decimal("2.25"),
            close_price=Decimal("2.60"),
            volume=150,
            volume_weighted_avg_price=Decimal("2.55"),
            number_of_transactions=25,
            adjusted=True,
        )
        with patch.object(options_handler.cache_manager, "load_bar", return_value=sample_bar):
            bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
            assert bar is not None
            assert bar.ticker == contract.ticker
            assert bar.volume > 0

    def test_get_options_chain(self, options_handler, sample_contracts):
        """Test getting complete options chain."""
        test_date = datetime.now()
        current_price = 600.0
        sample_bar = OptionBarDTO(
            ticker="O:SPY250115C00600000",
            timestamp=test_date,
            open_price=Decimal("1.50"),
            high_price=Decimal("1.60"),
            low_price=Decimal("1.40"),
            close_price=Decimal("1.55"),
            volume=1000,
            volume_weighted_avg_price=Decimal("1.52"),
            number_of_transactions=100,
            adjusted=True,
        )
        with (
            patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts),
            patch.object(options_handler.cache_manager, "load_bar", return_value=sample_bar),
        ):
            chain = options_handler.get_options_chain("SPY", test_date, current_price)
            assert chain.underlying_symbol == "SPY"
            assert chain.current_price == Decimal("600.0")
            assert len(chain.contracts) == len(sample_contracts)
            assert len(chain.bars) > 0

    def test_error_handling_missing_api_key(self, temp_dir):
        """Test error handling for missing API key."""
        with patch.dict(os.environ, {}, clear=False):
            if "POLYGON_API_KEY" in os.environ:
                del os.environ["POLYGON_API_KEY"]
            with pytest.raises(ValueError, match="Polygon.io API key is required"):
                OptionsHandler(api_key=None, cache_dir=temp_dir)

    def test_error_handling_invalid_symbol(self, temp_dir):
        """Test error handling for invalid symbol."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir)
        with pytest.raises(ValueError, match="Symbol is required and cannot be empty"):
            handler.get_contract_list_for_date("", datetime.now())

    def test_error_handling_invalid_strike_range(self):
        """Test error handling for invalid strike range."""
        with pytest.raises(ValueError, match="Min strike cannot be greater than max strike"):
            StrikeRangeDTO(min_strike=StrikePrice(Decimal("610.0")), max_strike=StrikePrice(Decimal("590.0")))

    def test_error_handling_invalid_expiration_range(self):
        """Test error handling for invalid expiration range."""
        with pytest.raises(ValueError, match="Min days cannot be greater than max days"):
            ExpirationRangeDTO(min_days=20, max_days=10)

    def test_api_failure_handling(self, options_handler):
        """Test handling of API failures."""
        test_date = datetime.now()
        with patch.object(options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API failure")):
            contracts = options_handler._fetch_contracts_from_api("SPY", test_date.date())
            assert contracts == []

    def test_cache_failure_handling(self, options_handler):
        """Test handling of cache failures."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", side_effect=Exception("Cache failure")):
            with patch.object(options_handler.api_retry_handler, "fetch_with_retry", return_value=Mock(results=[])):
                contracts = options_handler.get_contract_list_for_date("SPY", test_date)
                assert contracts == []

    def test_performance_basic(self, options_handler, sample_contracts):
        """Test basic performance."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            import time

            start_time = time.time()
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            end_time = time.time()
            processing_time = end_time - start_time
            assert processing_time < 1.0
            assert len(contracts) == len(sample_contracts)

    def test_memory_usage_basic(self, options_handler, sample_contracts):
        """Test basic memory usage."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            import psutil
            import gc

            process = psutil.Process()
            initial_memory = process.memory_info().rss
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            current_memory = process.memory_info().rss
            memory_increase = current_memory - initial_memory
            assert memory_increase < 100 * 1024 * 1024
            del contracts
            gc.collect()

    def test_validation_basic(self, options_handler, sample_contracts):
        """Test basic validation."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            for contract in contracts:
                assert isinstance(contract, OptionContractDTO)
                assert contract.ticker is not None
                assert contract.underlying_ticker == "SPY"
                assert contract.strike_price.value > 0
                assert contract.expiration_date.date > date.today()

    def test_integration_basic(self, options_handler, sample_contracts):
        """Test basic integration."""
        test_date = datetime.now()
        current_price = 600.0
        sample_bar = OptionBarDTO(
            ticker="O:SPY250115C00600000",
            timestamp=test_date,
            open_price=Decimal("1.50"),
            high_price=Decimal("1.60"),
            low_price=Decimal("1.40"),
            close_price=Decimal("1.55"),
            volume=1000,
            volume_weighted_avg_price=Decimal("1.52"),
            number_of_transactions=100,
            adjusted=True,
        )
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts) > 0
            contract = contracts[0]
            with (
                patch.object(options_handler.cache_manager, "load_bar", return_value=None),
                patch.object(options_handler, "_fetch_bar_from_api", return_value=None),
            ):
                bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
                assert bar is None
            with patch.object(options_handler.cache_manager, "load_bar", return_value=sample_bar):
                chain = options_handler.get_options_chain("SPY", test_date, current_price)
                assert chain.underlying_symbol == "SPY"
                assert chain.current_price == Decimal("600.0")
                assert len(chain.contracts) == len(contracts)


"\nComprehensive integration tests for Phase 5 OptionsHandler API.\n\nThis module tests the complete OptionsHandler functionality including:\n- Full API integration with real-world scenarios\n- Performance testing and optimization\n- Error handling and edge cases\n- Cache behavior and efficiency\n- Strategy integration examples\n"
import pytest
import tempfile
import shutil
from datetime import datetime, date, timedelta, time
from decimal import Decimal
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any
import time
import os
from algo_trading_engine.options_handler import OptionsHandler
from algo_trading_engine.dto import OptionContractDTO, OptionBarDTO, StrikeRangeDTO, ExpirationRangeDTO, OptionsChainDTO
from algo_trading_engine.vo import StrikePrice, ExpirationDate
from algo_trading_engine.options_helpers import OptionsRetrieverHelper
from algo_trading_engine.enums import OptionType
from algo_trading_engine._internal.common.cache.options_cache_manager import OptionsCacheManager


class TestOptionsHandlerPhase5Integration:
    """Comprehensive integration tests for the complete OptionsHandler API."""

    @pytest.fixture(autouse=True)
    def mock_api_calls(self, request):
        """Automatically mock all API calls for integration tests to prevent slow network calls.

        Skips mocking for tests that explicitly test API behavior (e.g., rate limiting).
        """
        if "rate_limiting" in request.node.name:
            yield
            return
        with (
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_bar_from_api", return_value=None),
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_contracts_from_api", return_value=[]),
        ):
            yield

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def options_handler(self, temp_dir):
        """Create OptionsHandler with temporary directory."""
        return OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_free_tier=True)

    @pytest.fixture
    def sample_contracts(self):
        """Create comprehensive sample contracts for testing."""
        contracts = []
        today = date.today()
        expirations = [
            (today + timedelta(days=10)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=15)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=20)).strftime(DateFormats.EXPIRATION),
            (today + timedelta(days=40)).strftime(DateFormats.EXPIRATION),
        ]
        strikes = [580.0, 585.0, 590.0, 595.0, 600.0, 605.0, 610.0, 615.0, 620.0]
        for exp_str in expirations:
            for strike in strikes:
                call_ticker = f"O:SPY250115C{int(strike * 1000):08d}"
                call_contract = OptionContractDTO(
                    ticker=call_ticker,
                    underlying_ticker="SPY",
                    contract_type=OptionType.CALL,
                    strike_price=StrikePrice(Decimal(str(strike))),
                    expiration_date=ExpirationDate(datetime.strptime(exp_str, DateFormats.EXPIRATION).date()),
                    exercise_style="american",
                    shares_per_contract=100,
                    primary_exchange="BATO",
                    cfi="OCASPS",
                )
                contracts.append(call_contract)
                put_ticker = f"O:SPY250115P{int(strike * 1000):08d}"
                put_contract = OptionContractDTO(
                    ticker=put_ticker,
                    underlying_ticker="SPY",
                    contract_type=OptionType.PUT,
                    strike_price=StrikePrice(Decimal(str(strike))),
                    expiration_date=ExpirationDate(datetime.strptime(exp_str, DateFormats.EXPIRATION).date()),
                    exercise_style="american",
                    shares_per_contract=100,
                    primary_exchange="BATO",
                    cfi="OCASPS",
                )
                contracts.append(put_contract)
        return contracts

    @pytest.fixture
    def sample_bars(self, sample_contracts):
        """Create sample bar data for all contracts."""
        bars = {}
        base_time = datetime(2025, 1, 10, 16, 0, 0)
        for i, contract in enumerate(sample_contracts):
            bar = OptionBarDTO(
                ticker=contract.ticker,
                timestamp=base_time + timedelta(minutes=i % 60),
                open_price=Decimal("2.50"),
                high_price=Decimal("2.75"),
                low_price=Decimal("2.25"),
                close_price=Decimal("2.60"),
                volume=150 + i % 50 * 10,
                volume_weighted_avg_price=Decimal("2.55"),
                number_of_transactions=25 + i % 20,
                adjusted=True,
            )
            bars[contract.ticker] = bar
        return bars

    def test_complete_api_workflow(self, options_handler, sample_contracts, sample_bars):
        """Test complete API workflow from contracts to strategy analysis."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            with patch.object(
                options_handler.cache_manager,
                "load_bar",
                side_effect=lambda s, d, t, timespan="day", bar_time=None: sample_bars.get(t),
            ):
                strike_range = StrikeRangeDTO(
                    min_strike=StrikePrice(Decimal("590.0")), max_strike=StrikePrice(Decimal("610.0"))
                )
                expiration_range = ExpirationRangeDTO(min_days=1, max_days=30)
                contracts = options_handler.get_contract_list_for_date(
                    "SPY", test_date, strike_range=strike_range, expiration_range=expiration_range
                )
                assert len(contracts) > 0
                assert all((590.0 <= float(c.strike_price.value) <= 610.0 for c in contracts))
                contract = contracts[0]
                bar = options_handler.get_option_bar("SPY", contract.ticker, test_date)
                assert bar is not None
                assert bar.ticker == contract.ticker
                assert bar.volume > 0
                current_price = 600.0
                chain = options_handler.get_options_chain(
                    "SPY", test_date, current_price, strike_range=strike_range, expiration_range=expiration_range
                )
                assert chain.underlying_symbol == "SPY"
                assert chain.current_price == Decimal("600.0")
                assert len(chain.contracts) > 0
                assert len(chain.bars) > 0
                calls = chain.get_calls()
                puts = chain.get_puts()
                assert len(calls) > 0
                assert len(puts) > 0
                atm_contracts = OptionsRetrieverHelper.find_atm_contracts(contracts, current_price)
                assert atm_contracts[0] is not None
                assert atm_contracts[1] is not None
                credit_spread_legs = OptionsRetrieverHelper.find_credit_spread_legs(
                    contracts, current_price, "2025-01-15", OptionType.CALL, spread_width=5
                )
                if credit_spread_legs[0] and credit_spread_legs[1]:
                    short_leg, long_leg = credit_spread_legs
                    net_credit = OptionsRetrieverHelper.calculate_credit_spread_premium(2.5, 1.0)
                    assert net_credit == 1.5

    def test_performance_with_large_dataset(self, options_handler):
        """Test performance with large dataset."""
        large_contracts = []
        for i in range(1000):
            strike = 580.0 + i % 20 * 2.0
            exp_date = date(2025, 12, 15) + timedelta(days=i % 4 * 7)
            contract = OptionContractDTO(
                ticker=f"O:SPY250115C{int(strike * 1000):08d}",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL if i % 2 == 0 else OptionType.PUT,
                strike_price=StrikePrice(Decimal(str(strike))),
                expiration_date=ExpirationDate(exp_date),
                exercise_style="american",
                shares_per_contract=100,
            )
            large_contracts.append(contract)
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=large_contracts):
            start_time = time.time()
            strike_range = StrikeRangeDTO(
                min_strike=StrikePrice(Decimal("590.0")), max_strike=StrikePrice(Decimal("610.0"))
            )
            filtered_contracts = options_handler.get_contract_list_for_date("SPY", test_date, strike_range=strike_range)
            end_time = time.time()
            processing_time = end_time - start_time
            assert processing_time < 1.0
            assert len(filtered_contracts) > 0
            assert all((590.0 <= float(c.strike_price.value) <= 610.0 for c in filtered_contracts))

    def test_cache_efficiency(self, options_handler, sample_contracts):
        """Test cache efficiency and behavior."""
        test_date = datetime.now()
        cache_manager = Mock()
        options_handler.cache_manager = cache_manager
        cache_manager.load_contracts.return_value = sample_contracts
        cache_manager.load_bar.return_value = None
        contracts1 = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts1) == len(sample_contracts)
        cache_manager.load_contracts.assert_called_once()
        contracts2 = options_handler.get_contract_list_for_date("SPY", test_date)
        assert len(contracts2) == len(contracts1)
        assert cache_manager.load_contracts.call_count == 2

    def test_error_handling_comprehensive(self, options_handler):
        """Test comprehensive error handling scenarios."""
        with pytest.raises(ValueError, match="Symbol is required and cannot be empty"):
            options_handler.get_contract_list_for_date("", datetime.now())
        with pytest.raises((ValueError, TypeError)):
            options_handler.get_contract_list_for_date("SPY", "invalid_date")
        with pytest.raises(ValueError):
            StrikeRangeDTO(min_strike=StrikePrice(Decimal("610.0")), max_strike=StrikePrice(Decimal("590.0")))
        with pytest.raises(ValueError):
            ExpirationRangeDTO(min_days=20, max_days=10)

    def test_memory_efficiency(self, options_handler, sample_contracts):
        """Test memory efficiency with large datasets."""
        import psutil
        import gc

        process = psutil.Process()
        initial_memory = process.memory_info().rss
        large_contracts = sample_contracts * 100
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=large_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            current_memory = process.memory_info().rss
            memory_increase = current_memory - initial_memory
            assert memory_increase < 100 * 1024 * 1024
            gc.collect()
            final_memory = process.memory_info().rss
            assert final_memory < current_memory + 50 * 1024 * 1024

    def test_concurrent_access(self, options_handler, sample_contracts):
        """Test concurrent access to OptionsHandler."""
        import threading
        import queue

        test_date = datetime.now()
        results = queue.Queue()
        errors = queue.Queue()

        def worker(worker_id):
            try:
                with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
                    contracts = options_handler.get_contract_list_for_date("SPY", test_date)
                    results.put((worker_id, len(contracts)))
            except Exception as e:
                errors.put((worker_id, str(e)))

        threads = []
        for i in range(5):
            thread = threading.Thread(target=worker, args=(i,))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()
        assert errors.empty(), f"Errors occurred: {list(errors.queue)}"
        worker_results = list(results.queue)
        assert len(worker_results) == 5
        assert all((result[1] == len(sample_contracts) for result in worker_results))

    def test_strategy_integration_example(self, options_handler, sample_contracts, sample_bars):
        """Test integration with a realistic strategy scenario."""
        test_date = datetime.now()
        current_price = 600.0
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            with patch.object(
                options_handler.cache_manager,
                "load_bar",
                side_effect=lambda s, d, t, timespan="day", bar_time=None: sample_bars.get(t),
            ):
                target_expiration = "2025-01-15"
                contracts = options_handler.get_contract_list_for_date("SPY", test_date)
                exp_contracts = OptionsRetrieverHelper.find_contracts_by_expiration(contracts, target_expiration)
                call_short, call_long = OptionsRetrieverHelper.find_credit_spread_legs(
                    exp_contracts, current_price, target_expiration, OptionType.CALL, spread_width=5
                )
                if call_short and call_long:
                    short_premium = 2.5
                    long_premium = 1.0
                    net_credit = OptionsRetrieverHelper.calculate_credit_spread_premium(short_premium, long_premium)
                    spread_width = float(call_long.strike_price.value) - float(call_short.strike_price.value)
                    max_profit = net_credit
                    max_loss = spread_width - net_credit
                    breakeven = OptionsRetrieverHelper.calculate_breakeven_points(
                        call_short, net_credit, OptionType.CALL
                    )
                    assert net_credit == 1.5
                    assert max_profit == net_credit
                    assert max_loss > 0
                    assert breakeven[0] == breakeven[1]

    def test_data_consistency(self, options_handler, sample_contracts):
        """Test data consistency across different API calls."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            contracts1 = options_handler.get_contract_list_for_date("SPY", test_date)
            contracts2 = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts1) == len(contracts2)
            assert all((c1.ticker == c2.ticker for c1, c2 in zip(contracts1, contracts2)))
            strike_range = StrikeRangeDTO(
                min_strike=StrikePrice(Decimal("590.0")), max_strike=StrikePrice(Decimal("610.0"))
            )
            filtered_contracts = options_handler.get_contract_list_for_date("SPY", test_date, strike_range=strike_range)
            assert len(filtered_contracts) <= len(contracts1)
            assert all((590.0 <= float(c.strike_price.value) <= 610.0 for c in filtered_contracts))

    def test_edge_cases(self, options_handler):
        """Test edge cases and boundary conditions."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts) == 0
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=None):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts) == 0
        invalid_contracts = [None, "invalid", {}]
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=invalid_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", test_date)
            assert len(contracts) == 3

    def test_api_rate_limiting(self, options_handler):
        """Test API rate limiting behavior."""
        test_date = market_now().date()
        api_call_count = 0

        def mock_fetch_func(*_args, **_kwargs):
            nonlocal api_call_count
            api_call_count += 1
            return Mock(results=[])

        with patch.object(options_handler.api_retry_handler, "fetch_with_retry") as mock_retry:
            mock_retry.side_effect = mock_fetch_func
            for _ in range(3):
                options_handler._fetch_contracts_from_api("SPY", test_date)
            assert api_call_count == 3

    def test_comprehensive_validation(self, options_handler, sample_contracts):
        """Test comprehensive data validation."""
        test_date = datetime.now()
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=sample_contracts):
            for contract in sample_contracts[:5]:
                validation_errors = OptionsRetrieverHelper.validate_contract_data(contract)
                assert len(validation_errors) == 0, f"Validation errors: {validation_errors}"
            stats = OptionsRetrieverHelper.calculate_contract_statistics(sample_contracts)
            assert stats["total_contracts"] > 0
            assert stats["calls"] > 0
            assert stats["puts"] > 0
            assert stats["strike_range"] is not None
            min_strike, max_strike = stats["strike_range"]
            assert min_strike > 0
            assert max_strike > min_strike


class TestOptionsHandlerErrorHandling:
    """Test error handling and edge cases."""

    @pytest.fixture(autouse=True)
    def mock_api_calls(self, request):
        """Automatically mock all API calls to prevent slow network calls.

        Skips mocking for tests that explicitly test API behavior.
        """
        test_name = request.node.name
        skip_mocking = any(["api_failure" in test_name, "api_rate_limiting" in test_name])
        if skip_mocking:
            yield
            return
        with (
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_bar_from_api", return_value=None),
            patch("algo_trading_engine.options_handler.OptionsHandler._fetch_contracts_from_api", return_value=[]),
        ):
            yield

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def options_handler(self, temp_dir):
        """Create OptionsHandler with temporary directory."""
        return OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_free_tier=True)

    def test_invalid_initialization_parameters(self, temp_dir):
        """Test error handling for invalid initialization parameters."""
        with patch.dict(os.environ, {}, clear=False):
            if "POLYGON_API_KEY" in os.environ:
                del os.environ["POLYGON_API_KEY"]
            with pytest.raises(ValueError, match="Polygon.io API key is required"):
                OptionsHandler(api_key=None, cache_dir=temp_dir)
        with patch.dict(os.environ, {}, clear=False):
            if "POLYGON_API_KEY" in os.environ:
                del os.environ["POLYGON_API_KEY"]
            with pytest.raises(ValueError, match="Polygon.io API key is required"):
                OptionsHandler(api_key="", cache_dir=temp_dir)
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir)
        with pytest.raises(ValueError, match="Symbol is required and cannot be empty"):
            handler.get_contract_list_for_date("", datetime.now())
        with pytest.raises(ValueError, match="Symbol is required and cannot be empty"):
            handler.get_contract_list_for_date(cast(str, None), datetime.now())

    def test_invalid_contract_parameters(self, options_handler):
        """Test error handling for invalid ticker parameters."""
        result = options_handler.get_option_bar("SPY", "", datetime.now())
        assert result is None
        result = options_handler.get_option_bar("SPY", None, datetime.now())
        assert result is None

    def test_invalid_filter_parameters(self):
        """Test error handling for invalid filter parameters."""
        with pytest.raises(ValueError, match="Min strike cannot be greater than max strike"):
            StrikeRangeDTO(min_strike=StrikePrice(Decimal("610.0")), max_strike=StrikePrice(Decimal("590.0")))
        with pytest.raises(ValueError, match="Tolerance cannot be negative"):
            StrikeRangeDTO(target_strike=StrikePrice(Decimal("600.0")), tolerance=Decimal("-1.0"))
        with pytest.raises(ValueError, match="Min days cannot be greater than max days"):
            ExpirationRangeDTO(min_days=20, max_days=10)
        with pytest.raises(ValueError, match="Min days cannot be negative"):
            ExpirationRangeDTO(min_days=-1, max_days=10)
        with pytest.raises(ValueError, match="Max days cannot be negative"):
            ExpirationRangeDTO(min_days=None, max_days=-1)

    def test_api_failure_handling(self, options_handler):
        """Test handling of API failures."""
        with patch.object(options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API timeout")):
            contracts = options_handler._fetch_contracts_from_api("SPY", date.today())
            assert contracts == []
        with patch.object(
            options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("Rate limit exceeded")
        ):
            contracts = options_handler._fetch_contracts_from_api("SPY", date.today())
            assert contracts == []
        with patch.object(
            options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("Authentication failed")
        ):
            contracts = options_handler._fetch_contracts_from_api("SPY", date.today())
            assert contracts == []
        with patch.object(
            options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("Network error")
        ):
            contracts = options_handler._fetch_contracts_from_api("SPY", date.today())
            assert contracts == []

    def test_cache_corruption_handling(self, options_handler):
        """Test handling of corrupted cache files."""
        with patch.object(options_handler.cache_manager, "load_contracts", side_effect=Exception("Cache corruption")):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts == []
        with patch.object(options_handler.cache_manager, "load_bar", side_effect=Exception("Cache corruption")):
            bar = options_handler.get_option_bar("SPY", "test_ticker", datetime.now())
            assert bar is None
        with patch.object(options_handler.cache_manager, "save_contracts", side_effect=Exception("Cache write error")):
            options_handler._cache_contracts("SPY", datetime.now(), [])

    def test_invalid_data_handling(self, options_handler):
        """Test handling of invalid data from API."""
        invalid_contract_data = [
            None,
            {},
            {"invalid": "data"},
            {"ticker": None, "strike_price": 100},
            {"ticker": "test", "strike_price": None},
            {"ticker": "test", "strike_price": "invalid"},
            {"ticker": "test", "strike_price": -100},
            {"ticker": "test", "strike_price": 100, "contract_type": "invalid"},
            {"ticker": "test", "strike_price": 100, "expiration_date": "invalid_date"},
        ]
        for invalid_data in invalid_contract_data:
            with patch.object(
                options_handler.api_retry_handler, "fetch_with_retry", return_value=Mock(results=invalid_data)
            ):
                contracts = options_handler._fetch_contracts_from_api("SPY", date.today())
                assert isinstance(contracts, list)
        invalid_bar_data = [
            None,
            {},
            {"invalid": "data"},
            {"o": None, "h": 100, "l": 90, "c": 95},
            {"o": 100, "h": None, "l": 90, "c": 95},
            {"o": 100, "h": 100, "l": None, "c": 95},
            {"o": 100, "h": 100, "l": 90, "c": None},
            {"o": -100, "h": 100, "l": 90, "c": 95},
            {"o": 100, "h": 90, "l": 100, "c": 95},
        ]
        for invalid_data in invalid_bar_data:
            with patch.object(
                options_handler.api_retry_handler,
                "fetch_with_retry",
                return_value=Mock(results=[invalid_data] if invalid_data else []),
            ):
                bar = options_handler._fetch_bar_from_api("test_ticker", date.today(), 1, "day")
                assert bar is None or isinstance(bar, OptionBarDTO)

    def test_edge_cases_and_boundary_conditions(self, options_handler):
        """Test edge cases and boundary conditions."""
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts == []
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=None):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts == []
        valid_contract = OptionContractDTO(
            ticker="O:SPY250115C00600000",
            underlying_ticker="SPY",
            contract_type=OptionType.CALL,
            strike_price=StrikePrice(Decimal("600.0")),
            expiration_date=ExpirationDate(date(2025, 1, 15)),
            exercise_style="american",
            shares_per_contract=100,
        )
        mixed_contracts = [valid_contract, None, "invalid", {}, valid_contract]
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=mixed_contracts):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert len(contracts) == 5
            valid_contracts = [c for c in contracts if isinstance(c, OptionContractDTO)]
            assert len(valid_contracts) == 2
        extreme_contract = OptionContractDTO(
            ticker="O:SPY250115C00950000",
            underlying_ticker="SPY",
            contract_type=OptionType.CALL,
            strike_price=StrikePrice(Decimal("9500.00")),
            expiration_date=ExpirationDate(date(2030, 12, 31)),
            exercise_style="american",
            shares_per_contract=100,
        )
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[extreme_contract]):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert len(contracts) == 1
            assert contracts[0].strike_price.value == Decimal("9500.00")

    def test_concurrent_error_handling(self, options_handler):
        """Test error handling in concurrent scenarios."""
        import threading
        import queue

        errors = queue.Queue()
        results = queue.Queue()

        def worker(worker_id):
            try:
                if worker_id % 2 == 0:
                    with patch.object(
                        options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API failure")
                    ):
                        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
                            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
                            results.put((worker_id, len(contracts)))
                else:
                    with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
                        contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
                        results.put((worker_id, len(contracts)))
            except Exception as e:
                errors.put((worker_id, str(e)))

        threads = []
        for i in range(5):
            thread = threading.Thread(target=worker, args=(i,))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()
        worker_results = list(results.queue)
        worker_errors = list(errors.queue)
        assert len(worker_results) + len(worker_errors) == 5
        assert len(worker_results) >= 2
        assert len(worker_errors) <= 3

    def test_graceful_degradation(self, options_handler):
        """Test graceful degradation when components fail."""
        with patch.object(options_handler.cache_manager, "load_contracts", side_effect=Exception("Cache failure")):
            with patch.object(
                options_handler.cache_manager, "save_contracts", side_effect=Exception("Cache write failure")
            ):
                with patch.object(options_handler.api_retry_handler, "fetch_with_retry", return_value=Mock(results=[])):
                    contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
                    assert contracts == []
        with patch.object(options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API failure")):
            contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts == []
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
            with patch.object(
                options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API failure")
            ):
                contracts = options_handler.get_contract_list_for_date("SPY", datetime.now())
                assert contracts == []

    def test_error_message_clarity(self, options_handler):
        """Test that error messages are clear and helpful."""
        test_date = datetime.now()
        test_contracts = []
        options_handler._cache_contracts("SPY", test_date, test_contracts)
        with pytest.raises(ValueError) as exc_info:
            StrikeRangeDTO(min_strike=StrikePrice(Decimal("610.0")), max_strike=StrikePrice(Decimal("590.0")))
        error_message = str(exc_info.value)
        assert "Min strike cannot be greater than max strike" in error_message
        import os

        original_key = os.environ.get("POLYGON_API_KEY")
        try:
            if "POLYGON_API_KEY" in os.environ:
                del os.environ["POLYGON_API_KEY"]
            with pytest.raises(ValueError) as exc_info:
                OptionsHandler(api_key=None, cache_dir="temp")
            error_message = str(exc_info.value)
            assert "Polygon.io API key is required" in error_message
        finally:
            if original_key:
                os.environ["POLYGON_API_KEY"] = original_key

    def test_recovery_from_errors(self, options_handler):
        """Test recovery from various error conditions."""
        with patch.object(options_handler.api_retry_handler, "fetch_with_retry", side_effect=Exception("API failure")):
            contracts1 = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts1 == []
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
            contracts2 = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts2 == []
        with patch.object(options_handler.cache_manager, "load_contracts", side_effect=Exception("Cache corruption")):
            contracts1 = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts1 == []
        with patch.object(options_handler.cache_manager, "load_contracts", return_value=[]):
            contracts2 = options_handler.get_contract_list_for_date("SPY", datetime.now())
            assert contracts2 == []


class TestOptionsHandlerUseCache:
    """Test cases for OptionsHandler use_cache parameter."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def sample_contracts(self):
        """Create sample contracts for testing."""
        future_date = date.today() + timedelta(days=30)
        return [
            OptionContractDTO(
                ticker="O:SPY211119C00045000",
                underlying_ticker="SPY",
                contract_type=OptionType.CALL,
                strike_price=StrikePrice(Decimal("450.0")),
                expiration_date=ExpirationDate(future_date),
                exercise_style="american",
                shares_per_contract=100,
                primary_exchange="BATO",
                cfi="OCASPS",
                additional_underlyings=None,
            )
        ]

    @pytest.fixture
    def sample_bar(self):
        """Create a sample OptionBarDTO for testing."""
        return OptionBarDTO(
            ticker="O:SPY211119C00045000",
            timestamp=datetime.now(),
            open_price=Decimal("5.0"),
            high_price=Decimal("6.0"),
            low_price=Decimal("4.5"),
            close_price=Decimal("5.5"),
            volume=50,
            volume_weighted_avg_price=Decimal("5.2"),
            number_of_transactions=10,
        )

    def test_use_cache_defaults_to_true(self, temp_dir):
        """Test that use_cache defaults to True."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir)
        assert handler.use_cache is True

    def test_use_cache_can_be_set_to_false(self, temp_dir):
        """Test that use_cache can be disabled."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_cache=False)
        assert handler.use_cache is False

    def test_cache_contracts_skipped_when_use_cache_false(self, temp_dir, sample_contracts):
        """Test that _cache_contracts does not write when use_cache=False."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_cache=False)
        with patch.object(handler.cache_manager, "save_contracts") as mock_save:
            handler._cache_contracts("SPY", datetime.now(), sample_contracts)
            mock_save.assert_not_called()

    def test_cache_contracts_writes_when_use_cache_true(self, temp_dir, sample_contracts):
        """Test that _cache_contracts writes when use_cache=True."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_cache=True)
        with patch.object(handler.cache_manager, "save_contracts") as mock_save:
            handler._cache_contracts("SPY", datetime.now(), sample_contracts)
            mock_save.assert_called_once()

    def test_cache_bar_skipped_when_use_cache_false(self, temp_dir, sample_bar):
        """Test that _cache_bar does not write when use_cache=False."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_cache=False)
        with patch.object(handler.cache_manager, "save_bar") as mock_save:
            handler._cache_bar("SPY", datetime.now(), "O:SPY211119C00045000", sample_bar)
            mock_save.assert_not_called()

    def test_cache_bar_writes_when_use_cache_true(self, temp_dir, sample_bar):
        """Test that _cache_bar writes when use_cache=True."""
        handler = OptionsHandler(api_key="test_key", cache_dir=temp_dir, use_cache=True)
        with patch.object(handler.cache_manager, "save_bar") as mock_save:
            handler._cache_bar("SPY", datetime.now(), "O:SPY211119C00045000", sample_bar)
            mock_save.assert_called_once()
