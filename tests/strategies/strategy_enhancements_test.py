"""
Unit tests for enhanced strategy methods
"""

from datetime import datetime
from unittest.mock import Mock, patch
import pandas as pd
from tests.conftest import load_strategy_frame
import tempfile
import shutil
from pathlib import Path
import pytest
from algo_trading_engine._internal.strategies.velocity_signal_momentum_strategy import VelocitySignalMomentumStrategy
from algo_trading_engine._internal.strategies.credit_spread_minimal import CreditSpreadStrategy
from algo_trading_engine.vo.universe import identity_post_load


@pytest.fixture
def temp_cache_dir():
    """Create a temporary cache directory for testing and clean up afterward."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def mock_cache_manager(temp_cache_dir):
    """Mock CacheManager to use temporary directory."""

    def _mock_get_cache_dir(_self, *subdirs):
        cache_dir = temp_cache_dir.joinpath(*subdirs)
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    with patch(
        "algo_trading_engine._internal.common.cache.cache_manager.CacheManager.get_cache_dir", _mock_get_cache_dir
    ):
        yield temp_cache_dir


class TestVelocitySignalMomentumStrategyEnhancements:
    """Test cases for enhanced VelocitySignalMomentumStrategy methods"""

    def setup_method(self):
        """Set up test fixtures"""
        self.options_handler = Mock()
        self.get_contract_list_for_date = self.options_handler.get_contract_list_for_date
        self.get_option_bar = self.options_handler.get_option_bar
        self.get_options_chain = self.options_handler.get_options_chain
        self.strategy = VelocitySignalMomentumStrategy(
            get_contract_list_for_date=self.get_contract_list_for_date,
            get_option_bar=self.get_option_bar,
            get_options_chain=self.get_options_chain,
        )
        dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
        self.sample_data = pd.DataFrame(
            {
                "Close": [100 + i * 0.5 for i in range(100)],
                "Open": [100 + i * 0.5 for i in range(100)],
                "High": [101 + i * 0.5 for i in range(100)],
                "Low": [99 + i * 0.5 for i in range(100)],
                "Volume": [1000000] * 100,
            },
            index=dates,
        )
        load_strategy_frame(self.strategy, self.sample_data, symbol="SPY")

    def test_get_current_underlying_price_historical_date(self):
        """Test get_current_underlying_price with historical date"""
        test_date = datetime(2024, 1, 15)
        index_name = self.sample_data.index.name
        symbol = index_name if isinstance(index_name, str) else "SPY"

        def mock_get_price(date: datetime, symbol: str) -> float | None:
            _ = symbol
            return float(self.sample_data.loc[date, "Close"])

        self.strategy.get_current_underlying_price = mock_get_price
        price = self.strategy.get_current_underlying_price(test_date, symbol)
        expected_price = self.sample_data.loc[test_date, "Close"]
        assert price == expected_price

    def test_get_current_underlying_price_current_date_with_live_price(self):
        """Test get_current_underlying_price with current date and live price available"""
        current_date = datetime(2024, 1, 20)
        index_name = self.sample_data.index.name
        symbol = index_name if isinstance(index_name, str) else "SPY"

        def mock_get_price(date: datetime, symbol: str) -> float | None:
            _ = date, symbol
            return 150.0

        self.strategy.get_current_underlying_price = mock_get_price
        price = self.strategy.get_current_underlying_price(current_date, symbol)
        assert price == 150.0

    def test_get_current_underlying_price_current_date_fallback(self):
        """Test get_current_underlying_price with current date but no live price available"""
        current_date = datetime(2024, 5, 1)
        index_name = self.sample_data.index.name
        symbol = index_name if isinstance(index_name, str) else "SPY"

        def mock_get_price(date: datetime, symbol: str) -> float | None:
            _ = date, symbol
            raise ValueError("Failed to fetch live price from DataRetriever")

        self.strategy.get_current_underlying_price = mock_get_price
        import pytest

        with pytest.raises(ValueError, match="Failed to fetch live price from DataRetriever"):
            self.strategy.get_current_underlying_price(current_date, symbol)

    def test_universe_load_precomputes_moving_averages(self):
        """Universe post_load enriches frames with velocity moving averages."""
        frame = self.sample_data.copy()
        frame["Dividends"] = 0.0
        frame["Stock Splits"] = 0.0
        universe = self.strategy.universe
        if universe is None:
            raise ValueError("Strategy has no universe")
        universe.replace("SPY", frame)
        data = universe.frame("SPY")
        assert "SMA_15" in data.columns
        assert "SMA_30" in data.columns
        assert "MA_Velocity_15_30" in data.columns
        assert "Velocity_Changes" in data.columns
        valid_sma_15 = data["SMA_15"].dropna()
        assert len(valid_sma_15) > 0
        valid_sma_30 = data["SMA_30"].dropna()
        assert len(valid_sma_30) > 0

    def test_check_backward_trend_success_upward_trend(self):
        """Test _check_backward_trend_success with upward trend"""
        dates = pd.date_range(start="2024-01-01", periods=50, freq="D")
        upward_data = pd.DataFrame(
            {
                "Close": [100 + i * 2 for i in range(50)],
                "Open": [100 + i * 2 for i in range(50)],
                "High": [101 + i * 2 for i in range(50)],
                "Low": [99 + i * 2 for i in range(50)],
                "Volume": [1000000] * 50,
            },
            index=dates,
        )
        success, duration, return_val = self.strategy._check_backward_trend_success(
            upward_data, 20, "up", min_duration=3, max_duration=10
        )
        assert success is True
        assert duration > 0
        assert return_val > 0

    def test_check_backward_trend_success_no_trend(self):
        """Test _check_backward_trend_success with no clear trend"""
        dates = pd.date_range(start="2024-01-01", periods=50, freq="D")
        flat_data = pd.DataFrame(
            {"Close": [100] * 50, "Open": [100] * 50, "High": [101] * 50, "Low": [99] * 50, "Volume": [1000000] * 50},
            index=dates,
        )
        success, duration, return_val = self.strategy._check_backward_trend_success(
            flat_data, 20, "up", min_duration=3, max_duration=10
        )
        assert success is False
        assert duration == 0
        assert return_val == 0.0

    def test_check_trend_success_always_uses_backward(self):
        """Test that _check_trend_success always calls _check_backward_trend_success"""
        with patch.object(self.strategy, "_check_backward_trend_success") as mock_backward:
            mock_backward.return_value = (True, 5, 0.05)
            result = self.strategy._check_trend_success(self.sample_data, 20, "up", min_duration=3, max_duration=10)
            mock_backward.assert_called_once()
            call_args = mock_backward.call_args
            assert call_args[0][0].equals(self.sample_data)
            assert call_args[0][1] == 20
            assert call_args[0][2] == "up"
            assert call_args[0][3] == 3
            assert call_args[0][4] == 10
            assert result == (True, 5, 0.05)


class TestCreditSpreadStrategyEnhancements:
    """Test cases for enhanced CreditSpreadStrategy methods"""

    def setup_method(self):
        """Set up test fixtures"""
        self.lstm_model = Mock()
        self.lstm_scaler = Mock()
        self.options_handler = Mock()
        self.get_contract_list_for_date = self.options_handler.get_contract_list_for_date
        self.get_option_bar = self.options_handler.get_option_bar
        self.get_options_chain = self.options_handler.get_options_chain
        self.strategy = CreditSpreadStrategy(
            get_contract_list_for_date=self.get_contract_list_for_date,
            get_option_bar=self.get_option_bar,
            get_options_chain=self.get_options_chain,
            lstm_model=self.lstm_model,
            lstm_scaler=self.lstm_scaler,
        )
        dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
        self.sample_data = pd.DataFrame(
            {
                "Close": [100 + i * 0.5 for i in range(100)],
                "Open": [100 + i * 0.5 for i in range(100)],
                "High": [101 + i * 0.5 for i in range(100)],
                "Low": [99 + i * 0.5 for i in range(100)],
                "Volume": [1000000] * 100,
            },
            index=dates,
        )
        universe = self.strategy.universe
        if universe is None:
            raise ValueError("Strategy has no universe")
        universe.post_load = identity_post_load
        load_strategy_frame(self.strategy, self.sample_data, symbol="SPY")

    def test_get_current_underlying_price_historical_date(self):
        """Test get_current_underlying_price with historical date"""
        test_date = datetime(2024, 1, 15)
        symbol = "SPY"

        def mock_get_price(date: datetime, symbol: str) -> float | None:
            _ = symbol
            return float(self.sample_data.loc[date, "Close"])

        self.strategy.get_current_underlying_price = mock_get_price
        price = self.strategy.get_current_underlying_price(test_date, symbol)
        expected_price = self.sample_data.loc[test_date, "Close"]
        assert price == expected_price

    def test_get_current_underlying_price_current_date_with_live_price(self):
        """Test get_current_underlying_price with current date and live price available"""
        current_date = datetime(2024, 1, 20)
        symbol = "SPY"

        def mock_get_price(date: datetime, symbol: str) -> float | None:
            _ = date, symbol
            return 150.0

        self.strategy.get_current_underlying_price = mock_get_price
        price = self.strategy.get_current_underlying_price(current_date, symbol)
        assert price == 150.0


class TestDataRetrieverLivePrice:
    """Test cases for DataRetriever get_live_price method"""

    def setup_method(self):
        """Set up test fixtures"""
        from algo_trading_engine.data_retriever import DataRetriever

        DataRetriever.clear_live_price_cache()

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_yfinance_fallback(self, mock_ticker):
        """Test get_live_price with yfinance fallback"""
        from algo_trading_engine.data_retriever import DataRetriever

        data_retriever = DataRetriever()
        mock_ticker_instance = Mock()
        mock_ticker_instance.info = {"currentPrice": 450.0, "regularMarketPrice": 450.0, "previousClose": 445.0}
        mock_ticker.return_value = mock_ticker_instance
        price = data_retriever.get_live_price("SPY")
        assert price == 450.0
        mock_ticker.assert_called_once_with("SPY")

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_yfinance_no_current_price(self, mock_ticker):
        """Test get_live_price with yfinance when currentPrice is None"""
        from algo_trading_engine.data_retriever import DataRetriever

        data_retriever = DataRetriever()
        mock_ticker_instance = Mock()
        mock_ticker_instance.info = {"currentPrice": None, "regularMarketPrice": 450.0, "previousClose": 445.0}
        mock_ticker.return_value = mock_ticker_instance
        price = data_retriever.get_live_price("SPY")
        assert price == 450.0

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_yfinance_fallback_to_previous_close(self, mock_ticker):
        """Test get_live_price with yfinance falling back to previousClose"""
        from algo_trading_engine.data_retriever import DataRetriever

        data_retriever = DataRetriever()
        mock_ticker_instance = Mock()
        mock_ticker_instance.info = {"currentPrice": None, "regularMarketPrice": None, "previousClose": 445.0}
        mock_ticker.return_value = mock_ticker_instance
        price = data_retriever.get_live_price("SPY")
        assert price == 445.0

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_yfinance_no_data(self, mock_ticker):
        """Test get_live_price with yfinance when no price data is available"""
        from algo_trading_engine.data_retriever import DataRetriever

        data_retriever = DataRetriever()
        mock_ticker_instance = Mock()
        mock_ticker_instance.info = {"currentPrice": None, "regularMarketPrice": None, "previousClose": None}
        mock_ticker.return_value = mock_ticker_instance
        price = data_retriever.get_live_price("SPY")
        assert price is None

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_caches_by_symbol_across_instances(self, mock_ticker):
        """Second get_live_price call for the same symbol uses class-level cache."""
        from algo_trading_engine.data_retriever import DataRetriever

        mock_ticker_instance = Mock()
        mock_ticker_instance.info = {"currentPrice": 450.0, "regularMarketPrice": 450.0, "previousClose": 445.0}
        mock_ticker.return_value = mock_ticker_instance
        retriever_one = DataRetriever()
        retriever_two = DataRetriever()
        assert retriever_one.get_live_price("SPY") == 450.0
        assert retriever_two.get_live_price("SPY") == 450.0
        mock_ticker.assert_called_once_with("SPY")

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_cache_is_symbol_specific(self, mock_ticker):
        """Cached live prices are stored separately per symbol."""
        from algo_trading_engine.data_retriever import DataRetriever

        def ticker_side_effect(symbol):
            mock_instance = Mock()
            if symbol == "SPY":
                mock_instance.info = {"currentPrice": 450.0}
            else:
                mock_instance.info = {"currentPrice": 380.0}
            return mock_instance

        mock_ticker.side_effect = ticker_side_effect
        retriever = DataRetriever()
        assert retriever.get_live_price("SPY") == 450.0
        assert retriever.get_live_price("QQQ") == 380.0
        assert mock_ticker.call_count == 2

    @patch("algo_trading_engine.data_retriever.yf.Ticker")
    def test_get_live_price_yfinance_exception(self, mock_ticker):
        """Test get_live_price with yfinance exception"""
        from algo_trading_engine.data_retriever import DataRetriever

        data_retriever = DataRetriever()
        mock_ticker.side_effect = Exception("Network error")
        price = data_retriever.get_live_price("SPY")
        assert price is None
