"""Thread pool and plan-based rate limiting for Massive REST API requests."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Iterable, List, Optional, TypeVar

from massive import RESTClient
from pyrate_limiter import Duration, Limiter, Rate

T = TypeVar("T")
R = TypeVar("R")

_PERMIT_KEY = "massive"


class MassiveApiPlan(ABC):
    """Subscription-tier behavior for Massive REST concurrency and rate limits."""

    @property
    @abstractmethod
    def max_workers(self) -> int:
        """Thread pool and RESTClient connection pool size."""

    @abstractmethod
    def limiter(self) -> Optional[Limiter]:
        """Shared limiter for outbound requests, or None when unlimited."""


class OptionsStarterPlan(MassiveApiPlan):
    """Paid Options Starter: unlimited REST requests; bound concurrency only."""

    @property
    def max_workers(self) -> int:
        return 10

    def limiter(self) -> Optional[Limiter]:
        return None


class OptionsBasicPlan(MassiveApiPlan):
    """Free Options Basic: 5 REST requests per minute."""

    @property
    def max_workers(self) -> int:
        return 1

    def limiter(self) -> Optional[Limiter]:
        return Limiter(Rate(5, Duration.MINUTE))


class MassiveRequestExecutor:
    """Runs Massive REST work on a shared thread pool with optional rate limiting."""

    def __init__(self, api_key: str, plan: MassiveApiPlan) -> None:
        self._plan = plan
        self._limiter = plan.limiter()
        self._pool_local = threading.local()
        max_workers = plan.max_workers
        self.client = RESTClient(
            api_key=api_key,
            maxsize=max_workers,
            retries=5,
            connection_pool_kw={"block": True},
        )
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="massive-req",
        )

    def submit(self, fn: Callable[[], R]) -> Future[R]:
        """Schedule one API call on the pool without waiting for the result."""
        if self._in_pool_thread():
            future: Future[R] = Future()
            try:
                future.set_result(self._run_with_permit(fn))
            except Exception as exc:
                future.set_exception(exc)
            return future

        def task() -> R:
            self._pool_local.in_executor = True
            try:
                return self._run_with_permit(fn)
            finally:
                self._pool_local.in_executor = False

        return self._executor.submit(task)

    def call(self, fn: Callable[[], R]) -> R:
        """Execute one API call, applying the plan limiter and avoiding pool deadlock."""
        return self.submit(fn).result()

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> List[R]:
        """Execute fn for each item in parallel (or serialized on Basic), preserving order."""
        item_list = list(items)
        if not item_list:
            return []

        def task(item: T) -> R:
            self._pool_local.in_executor = True
            try:
                return self._run_with_permit(lambda: fn(item))
            finally:
                self._pool_local.in_executor = False

        if self._in_pool_thread():
            return [self._run_with_permit(lambda i=item: fn(i)) for item in item_list]

        futures = [self._executor.submit(task, item) for item in item_list]
        return [future.result() for future in futures]

    def close(self) -> None:
        """Shut down the worker pool."""
        self._executor.shutdown(wait=True)

    def _in_pool_thread(self) -> bool:
        return bool(getattr(self._pool_local, "in_executor", False))

    def _run_with_permit(self, fn: Callable[[], R]) -> R:
        if self._limiter is not None:
            self._limiter.try_acquire(_PERMIT_KEY)
        return fn()
