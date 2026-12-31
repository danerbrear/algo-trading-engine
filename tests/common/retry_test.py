"""Tests for retry_on_yahoo_rate_limit."""

from unittest.mock import MagicMock, patch

import pytest
from yfinance.exceptions import YFRateLimitError

from algo_trading_engine._internal.util.retry import retry_on_yahoo_rate_limit


def test_retry_on_yahoo_rate_limit_succeeds_without_sleep():
    with patch("algo_trading_engine._internal.util.retry.time.sleep") as sleep_mock:
        result = retry_on_yahoo_rate_limit(lambda: 42, max_attempts=3)

    assert result == 42
    sleep_mock.assert_not_called()


def test_retry_on_yahoo_rate_limit_succeeds_after_rate_limit():
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise YFRateLimitError()
        return "ok"

    with patch("algo_trading_engine._internal.util.retry.time.sleep") as sleep_mock:
        with patch("algo_trading_engine._internal.util.retry.random.uniform", return_value=1.0):
            result = retry_on_yahoo_rate_limit(flaky, max_attempts=3, base_seconds=10.0)

    assert result == "ok"
    assert calls["count"] == 3
    assert sleep_mock.call_count == 2
    sleep_mock.assert_any_call(10.0)
    sleep_mock.assert_any_call(20.0)


def test_retry_on_yahoo_rate_limit_exhausts_attempts():
    def always_rate_limited() -> None:
        raise YFRateLimitError()

    with patch("algo_trading_engine._internal.util.retry.time.sleep"):
        with patch("algo_trading_engine._internal.util.retry.random.uniform", return_value=1.0):
            with pytest.raises(YFRateLimitError):
                retry_on_yahoo_rate_limit(always_rate_limited, max_attempts=2)


def test_retry_on_yahoo_rate_limit_does_not_retry_other_exceptions():
    def fail() -> None:
        raise ValueError("invalid symbol")

    with patch("algo_trading_engine._internal.util.retry.time.sleep") as sleep_mock:
        with pytest.raises(ValueError, match="invalid symbol"):
            retry_on_yahoo_rate_limit(fail, max_attempts=5)

    sleep_mock.assert_not_called()


def test_retry_on_yahoo_rate_limit_invalid_max_attempts():
    with pytest.raises(ValueError, match="max_attempts"):
        retry_on_yahoo_rate_limit(MagicMock(), max_attempts=0)
