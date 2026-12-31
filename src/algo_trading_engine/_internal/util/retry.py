"""Retry helpers for transient external API failures."""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

from yfinance.exceptions import YFRateLimitError

from algo_trading_engine.logging import get_logger

T = TypeVar("T")

DEFAULT_YAHOO_RATE_LIMIT_MAX_ATTEMPTS = 10
DEFAULT_YAHOO_RATE_LIMIT_BASE_SECONDS = 1.0
DEFAULT_YAHOO_RATE_LIMIT_MAX_WAIT_SECONDS = 300.0


def retry_on_yahoo_rate_limit(
    fn: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_YAHOO_RATE_LIMIT_MAX_ATTEMPTS,
    base_seconds: float = DEFAULT_YAHOO_RATE_LIMIT_BASE_SECONDS,
    max_wait_seconds: float = DEFAULT_YAHOO_RATE_LIMIT_MAX_WAIT_SECONDS,
) -> T:
    """
    Run ``fn`` and retry on ``YFRateLimitError`` with exponential backoff and jitter.

    Yahoo does not return ``Retry-After`` through yfinance; waits use capped exponential
    backoff starting at ``base_seconds``.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(max_attempts):
        try:
            return fn()
        except YFRateLimitError:
            if attempt >= max_attempts - 1:
                raise
            wait_seconds = min(max_wait_seconds, base_seconds * (2**attempt))
            wait_seconds *= random.uniform(0.8, 1.2)
            get_logger().warning(
                f"Yahoo Finance rate limit hit; retrying in {wait_seconds:.1f}s "
                f"(attempt {attempt + 1} of {max_attempts})"
            )
            time.sleep(wait_seconds)

    raise RuntimeError("retry_on_yahoo_rate_limit exited without returning or raising")
