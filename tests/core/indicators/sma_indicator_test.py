"""
Unit tests for SMAIndicator
"""

import pytest
from datetime import datetime
from typing import cast
import pandas as pd

from algo_trading_engine.indicators.sma_indicator import SMAIndicator
from algo_trading_engine.enums import BarTimeInterval


def _as_datetime(value: object) -> datetime:
    assert isinstance(value, datetime)
    return value


class TestSMAIndicatorInitialization:
    """Test cases for SMAIndicator initialization"""

    def test_valid_creation_with_defaults(self):
        indicator = SMAIndicator(period=20, symbols=["SPY"])
        assert indicator.period == 20
        assert indicator.period_unit == BarTimeInterval.DAY
        assert indicator.column == "Close"
        assert indicator.value is None
        assert indicator.name == "SMA_20"

    def test_valid_creation_with_hourly_period(self):
        indicator = SMAIndicator(period=10, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)
        assert indicator.period == 10
        assert indicator.period_unit == BarTimeInterval.HOUR
        assert indicator.name == "SMA_10"

    def test_valid_creation_with_custom_column(self):
        indicator = SMAIndicator(period=5, symbols=["SPY"], column="Volume")
        assert indicator.column == "Volume"

    def test_invalid_period_zero_raises_error(self):
        with pytest.raises(ValueError, match="Period must be a positive integer"):
            SMAIndicator(period=0, symbols=["SPY"])

    def test_invalid_period_negative_raises_error(self):
        with pytest.raises(ValueError, match="Period must be a positive integer"):
            SMAIndicator(period=-3, symbols=["SPY"])

    def test_invalid_period_none_raises_error(self):
        with pytest.raises(ValueError, match="Period must be a positive integer"):
            SMAIndicator(period=cast(int, None), symbols=["SPY"])

    def test_empty_symbols_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one symbol"):
            SMAIndicator(period=3, symbols=[])


class TestSMAIndicatorDailyBars:
    """Test cases for SMA calculation with daily bars"""

    def _daily_data(self, start_date: str, closes: list[float]) -> pd.DataFrame:
        dates = pd.date_range(start=start_date, periods=len(closes), freq="D")
        return pd.DataFrame(
            {
                "Open": closes,
                "High": closes,
                "Low": closes,
                "Close": closes,
                "Volume": [1_000_000] * len(closes),
            },
            index=dates,
        )

    def test_exact_period_calculates_correctly(self):
        data = self._daily_data("2024-01-01", [10, 20, 30])
        indicator = SMAIndicator(period=3, symbols=["SPY"])
        indicator.update(datetime(2024, 1, 3), data)

        assert indicator.value == pytest.approx(20.0)

    def test_more_data_than_period_uses_last_n_bars(self):
        data = self._daily_data("2024-01-01", [100, 10, 20, 30])
        indicator = SMAIndicator(period=3, symbols=["SPY"])
        indicator.update(datetime(2024, 1, 4), data)

        # Should use last 3 bars: 10, 20, 30
        assert indicator.value == pytest.approx(20.0)

    def test_insufficient_data_is_noop(self):
        data = self._daily_data("2024-01-01", [10, 20])
        indicator = SMAIndicator(period=5, symbols=["SPY"])

        indicator.update(datetime(2024, 1, 2), data)
        assert indicator.value is None

    def test_sequential_updates_maintain_history(self):
        data = self._daily_data("2024-01-01", [10, 20, 30, 40, 50])
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        indicator.update(datetime(2024, 1, 3), data)
        assert indicator.value == pytest.approx(20.0)

        indicator.update(datetime(2024, 1, 4), data)
        assert indicator.value == pytest.approx(30.0)

        indicator.update(datetime(2024, 1, 5), data)
        assert indicator.value == pytest.approx(40.0)

        assert len(indicator.get_values()) == 3

    def test_get_value_at_returns_correct_value(self):
        data = self._daily_data("2024-01-01", [10, 20, 30, 40])
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        indicator.update(datetime(2024, 1, 3), data)
        indicator.update(datetime(2024, 1, 4), data)

        assert indicator.get_value_at(datetime(2024, 1, 3)) == pytest.approx(20.0)
        assert indicator.get_value_at(datetime(2024, 1, 4)) == pytest.approx(30.0)

    def test_single_bar_period(self):
        data = self._daily_data("2024-01-01", [42.5])
        indicator = SMAIndicator(period=1, symbols=["SPY"])
        indicator.update(datetime(2024, 1, 1), data)

        assert indicator.value == pytest.approx(42.5)

    def test_custom_column(self):
        dates = pd.date_range(start="2024-01-01", periods=3, freq="D")
        data = pd.DataFrame(
            {
                "Close": [10, 20, 30],
                "Volume": [100, 200, 300],
            },
            index=dates,
        )
        indicator = SMAIndicator(period=3, symbols=["SPY"], column="Volume")
        indicator.update(datetime(2024, 1, 3), data)

        assert indicator.value == pytest.approx(200.0)

    def test_missing_column_raises_error(self):
        data = self._daily_data("2024-01-01", [10, 20, 30])
        indicator = SMAIndicator(period=3, symbols=["SPY"], column="NonExistent")

        with pytest.raises(ValueError, match="Column 'NonExistent' not found"):
            indicator.update(datetime(2024, 1, 3), data)


class TestSMAIndicatorHourlyBars:
    """Test cases for SMA calculation with hourly bars"""

    def _hourly_data(self, start: str, closes: list[float]) -> pd.DataFrame:
        dates = pd.date_range(start=start, periods=len(closes), freq="h")
        return pd.DataFrame(
            {
                "Open": closes,
                "High": closes,
                "Low": closes,
                "Close": closes,
                "Volume": [100_000] * len(closes),
            },
            index=dates,
        )

    def test_hourly_sma_rolling_window(self):
        data = self._hourly_data("2024-01-01 09:00", [10, 20, 30, 40, 50])
        indicator = SMAIndicator(period=3, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)
        indicator.update(datetime(2024, 1, 1, 13, 0), data)

        # Last 3 bars: 30, 40, 50
        assert indicator.value == pytest.approx(40.0)

    def test_hourly_sma_filters_data_up_to_current_time(self):
        data = self._hourly_data("2024-01-01 09:00", [10, 20, 30, 40, 50])
        indicator = SMAIndicator(period=3, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)

        indicator.update(datetime(2024, 1, 1, 11, 0), data)

        # Data up to 11:00 → [10, 20, 30]; SMA = 20
        assert indicator.value == pytest.approx(20.0)


class TestSMAIndicatorWeekendBehavior:
    """Weekend timestamps do not update the indicator (no-op)."""

    def test_weekend_update_is_noop(self):
        dates = pd.date_range(start="2024-01-01", periods=5, freq="B")  # Mon-Fri
        data = pd.DataFrame(
            {
                "Close": [10, 20, 30, 40, 50],
            },
            index=dates,
        )
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        # 2024-01-06 is Saturday — update returns without writing a value
        indicator.update(datetime(2024, 1, 6), data)

        assert indicator.value is None
        assert len(indicator.get_values()) == 0


class TestSMAIndicatorWarmUpPeriod:
    """Test warm_up_period property"""

    def test_warm_up_period_matches_period(self):
        assert SMAIndicator(period=20, symbols=["SPY"]).warm_up_period == 20

    def test_warm_up_period_small(self):
        assert SMAIndicator(period=1, symbols=["SPY"]).warm_up_period == 1

    def test_warm_up_period_large(self):
        assert SMAIndicator(period=200, symbols=["SPY"]).warm_up_period == 200


class TestSMAIndicatorEdgeCases:
    """Edge cases and special scenarios"""

    def test_constant_prices_return_same_value(self):
        dates = pd.date_range(start="2024-01-01", periods=5, freq="D")
        data = pd.DataFrame({"Close": [100] * 5}, index=dates)
        indicator = SMAIndicator(period=5, symbols=["SPY"])
        indicator.update(datetime(2024, 1, 5), data)

        assert indicator.value == pytest.approx(100.0)

    def test_value_is_none_before_first_update(self):
        indicator = SMAIndicator(period=10, symbols=["SPY"])
        assert indicator.value is None

    def test_print_does_not_raise(self, capsys):
        indicator = SMAIndicator(period=3, symbols=["SPY"])
        indicator.print()
        captured = capsys.readouterr()
        assert "SMA_3" in captured.out

    def test_is_intraday_helper(self):
        assert SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.DAY)._is_intraday() is False
        assert SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)._is_intraday() is True
        assert SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.MINUTE)._is_intraday() is True


class TestSMAIndicatorDailyDedup:
    """Test that a DAY-period SMA only recalculates once per calendar day"""

    def _hourly_data(self) -> pd.DataFrame:
        """Hourly bars spanning four days — enough for a period-3 daily SMA"""
        days = [pd.date_range(start=f"2024-01-0{d} 09:00", periods=7, freq="h") for d in range(1, 5)]
        all_dates = days[0].append(days[1:])
        closes = [100.0 + i for i in range(len(all_dates))]
        return pd.DataFrame({"Close": closes}, index=all_dates)

    def test_second_call_same_day_is_noop(self):
        """Calling update twice on the same calendar day should only compute once"""
        data = self._hourly_data()
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        indicator.update(datetime(2024, 1, 3, 12, 0), data)
        first_value = indicator.value

        indicator.update(datetime(2024, 1, 3, 15, 0), data)
        second_value = indicator.value

        assert first_value == second_value
        assert len(indicator.get_values()) == 1

    def test_different_day_does_recalculate(self):
        """A new calendar day should produce a fresh calculation"""
        data = self._hourly_data()
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        indicator.update(datetime(2024, 1, 3, 15, 0), data)
        day3_value = indicator.value

        indicator.update(datetime(2024, 1, 4, 9, 0), data)
        day4_value = indicator.value

        assert len(indicator.get_values()) == 2
        assert day4_value != day3_value

    def test_hourly_period_unit_updates_every_bar(self):
        """An HOUR-period SMA should update on every hourly call, no dedup"""
        data = self._hourly_data()
        indicator = SMAIndicator(period=3, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)

        indicator.update(datetime(2024, 1, 1, 11, 0), data)
        indicator.update(datetime(2024, 1, 1, 12, 0), data)
        indicator.update(datetime(2024, 1, 1, 13, 0), data)

        assert len(indicator.get_values()) == 3

    def test_updated_dates_tracks_calendar_days(self):
        data = self._hourly_data()
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        assert len(indicator._updated_dates) == 0

        indicator.update(datetime(2024, 1, 3, 10, 0), data)
        assert datetime(2024, 1, 3).date() in indicator._updated_dates

        indicator.update(datetime(2024, 1, 4, 10, 0), data)
        assert datetime(2024, 1, 4).date() in indicator._updated_dates
        assert len(indicator._updated_dates) == 2

    def test_many_hourly_calls_same_day_only_one_value(self):
        """Simulate a full trading day of hourly bars hitting a daily SMA"""
        data = self._hourly_data()
        indicator = SMAIndicator(period=3, symbols=["SPY"])

        for hour in range(9, 16):
            indicator.update(datetime(2024, 1, 3, hour, 0), data)

        assert len(indicator.get_values()) == 1


class TestSMAIndicatorMultiplePeriods:
    """Verify that multiple SMA instances with different periods work independently"""

    def test_different_periods_produce_different_values(self):
        dates = pd.date_range(start="2024-01-01", periods=10, freq="D")
        closes = [float(i) for i in range(1, 11)]  # 1..10
        data = pd.DataFrame({"Close": closes}, index=dates)

        sma_3 = SMAIndicator(period=3, symbols=["SPY"])
        sma_5 = SMAIndicator(period=5, symbols=["SPY"])
        sma_10 = SMAIndicator(period=10, symbols=["SPY"])

        target = datetime(2024, 1, 10)
        sma_3.update(target, data)
        sma_5.update(target, data)
        sma_10.update(target, data)

        # SMA_3 of last 3: mean(8, 9, 10) = 9.0
        assert sma_3.value == pytest.approx(9.0)
        # SMA_5 of last 5: mean(6..10) = 8.0
        assert sma_5.value == pytest.approx(8.0)
        # SMA_10 of all: mean(1..10) = 5.5
        assert sma_10.value == pytest.approx(5.5)


class TestSMAGetValueAtBehavior:
    """Verify that get_value_at only returns values for bars that have been
    explicitly updated — mirrors the ATR equivalent for SMA."""

    def _hourly_data(self, n=10):
        dates = pd.date_range(start="2026-05-19 09:30:00", periods=n, freq="h")
        return pd.DataFrame(
            {
                "Open": [500 + i for i in range(n)],
                "High": [510 + i for i in range(n)],
                "Low": [490 + i for i in range(n)],
                "Close": [500 + i for i in range(n)],
                "Volume": [1_000_000] * n,
            },
            index=dates,
        )

    def test_all_bars_updated_has_historical_values(self):
        """Iterating every bar stores values at every qualifying bar."""
        sma = SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)
        data = self._hourly_data()
        for date in data.index:
            sma.update(date, data)
        for bar in data.index[sma.warm_up_period - 1 :]:
            assert sma.get_value_at(bar) is not None

    def test_single_update_only_stores_one_value(self):
        """A single update() at the latest bar stores exactly one entry."""
        sma = SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)
        data = self._hourly_data()
        latest = data.index[-1]
        sma.update(_as_datetime(latest), data)
        stored = sma.get_values()
        assert len(stored) == 1
        assert latest in stored.index

    def test_single_update_missing_historical_values(self):
        """A single update at the latest bar does not populate earlier bars."""
        sma = SMAIndicator(period=5, symbols=["SPY"], period_unit=BarTimeInterval.HOUR)
        data = self._hourly_data()
        sma.update(_as_datetime(data.index[-1]), data)
        assert sma.get_value_at(_as_datetime(data.index[5])) is None


class TestSMAIndicatorPrecompute:
    def test_precompute_matches_iterative_update(self):
        dates = pd.date_range(start="2024-01-01", periods=10, freq="D")
        data = pd.DataFrame({"Close": [float(i) for i in range(10)]}, index=dates)
        iterative = SMAIndicator(period=3, symbols=["SPY"])
        for ts in data.index:
            iterative.update(ts, data)
        vectorized = SMAIndicator(period=3, symbols=["SPY"])
        vectorized.precompute(data)
        for ts in data.index[iterative.warm_up_period - 1 :]:
            assert iterative.get_value_at(ts) == pytest.approx(vectorized.get_value_at(ts))

    def test_precompute_skips_weekends(self):
        dates = pd.DatetimeIndex(
            [
                datetime(2024, 1, 5),
                datetime(2024, 1, 6),
                datetime(2024, 1, 8),
            ]
        )
        data = pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=dates)
        indicator = SMAIndicator(period=1, symbols=["SPY"])
        indicator.precompute(data)
        assert datetime(2024, 1, 6) not in indicator.get_values().index

    def test_update_after_precompute_appends_new_bar(self):
        dates = pd.date_range(start="2024-01-01", periods=5, freq="D")
        data = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates)
        indicator = SMAIndicator(period=3, symbols=["SPY"])
        indicator.precompute(data.iloc[:4])
        new_date = _as_datetime(dates[4])
        indicator.update(new_date, data)
        assert indicator.get_value_at(new_date) == pytest.approx(4.0)

    def test_precompute_missing_column_raises_error(self):
        dates = pd.date_range(start="2024-01-01", periods=3, freq="D")
        data = pd.DataFrame({"Close": [10.0, 20.0, 30.0]}, index=dates)
        indicator = SMAIndicator(period=3, symbols=["SPY"], column="NonExistent")

        with pytest.raises(ValueError, match="Column 'NonExistent' not found"):
            indicator.precompute(data)

    def test_duplicate_column_raises_type_error(self):
        dates = pd.date_range(start="2024-01-01", periods=2, freq="D")
        data = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=pd.Index(["Close", "Close"]), index=dates)
        indicator = SMAIndicator(period=2, symbols=["SPY"])

        with pytest.raises(TypeError, match="did not resolve to a series"):
            indicator.precompute(data)

    def test_precompute_rejects_bars_that_are_not_naive_eastern(self):
        indicator = SMAIndicator(period=2, symbols=["SPY"])
        closes = {"Close": [10.0, 20.0, 30.0]}

        with pytest.raises(TypeError, match="Expected a DatetimeIndex"):
            indicator.precompute(pd.DataFrame(closes))

        aware = pd.date_range(start="2024-01-02", periods=3, freq="D", tz="UTC")
        with pytest.raises(ValueError, match="naive US/Eastern"):
            indicator.precompute(pd.DataFrame(closes, index=aware))
