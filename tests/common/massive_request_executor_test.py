"""Tests for MassiveRequestExecutor and plan-based rate limiting."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from algo_trading_engine._internal.common.massive_request_executor import (
    MassiveRequestExecutor,
    OptionsBasicPlan,
    OptionsStarterPlan,
    _PERMIT_KEY,
)


class TestMassiveApiPlans:
    def test_starter_plan_has_no_limiter_and_ten_workers(self):
        plan = OptionsStarterPlan()
        assert plan.max_workers == 10
        assert plan.limiter() is None

    def test_basic_plan_has_limiter_and_one_worker(self):
        plan = OptionsBasicPlan()
        assert plan.max_workers == 1
        limiter = plan.limiter()
        assert limiter is not None


@patch("algo_trading_engine._internal.common.massive_request_executor.RESTClient")
class TestMassiveRequestExecutor:
    def test_call_runs_fn_and_acquires_permit_when_limited(self, _mock_rest_client):
        limiter = Mock()
        plan = OptionsBasicPlan()

        with patch.object(OptionsBasicPlan, "limiter", return_value=limiter):
            executor = MassiveRequestExecutor("test-key", plan)
            invoked = []

            def work():
                invoked.append(True)
                return "ok"

            result = executor.call(work)

        assert result == "ok"
        assert invoked == [True]
        limiter.try_acquire.assert_called_once_with(_PERMIT_KEY)
        executor.close()

    def test_call_skips_limiter_on_starter_plan(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        assert executor.call(lambda: 42) == 42
        executor.close()

    def test_map_preserves_order(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        items = [1, 2, 3]
        results = executor.map(lambda n: n * 10, items)
        assert results == [10, 20, 30]
        executor.close()

    def test_map_acquires_permit_per_item_on_basic_plan(self, _mock_rest_client):
        limiter = Mock()
        plan = OptionsBasicPlan()

        with patch.object(OptionsBasicPlan, "limiter", return_value=limiter):
            executor = MassiveRequestExecutor("test-key", plan)
            results = executor.map(lambda x: x + 1, [1, 2])

        assert results == [2, 3]
        assert limiter.try_acquire.call_count == 2
        executor.close()

    def test_call_from_pool_thread_runs_inline(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        pool = ThreadPoolExecutor(max_workers=1)

        def nested():
            return executor.call(lambda: "inline")

        try:
            assert pool.submit(nested).result() == "inline"
        finally:
            pool.shutdown(wait=True)
            executor.close()

    def test_submit_returns_before_work_finishes(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        started = threading.Event()
        release = threading.Event()

        def slow_work():
            started.set()
            release.wait(timeout=5)
            return "done"

        try:
            future = executor.submit(slow_work)
            assert started.wait(timeout=2)
            assert not future.done()
            release.set()
            assert future.result(timeout=2) == "done"
        finally:
            executor.close()

    def test_submit_allows_overlapping_work_on_starter_plan(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        in_flight = 0
        max_seen = 0
        lock = threading.Lock()
        barrier = threading.Barrier(2)

        def overlapping_work(value: int) -> int:
            nonlocal in_flight, max_seen
            with lock:
                in_flight += 1
                max_seen = max(max_seen, in_flight)
            barrier.wait(timeout=2)
            with lock:
                in_flight -= 1
            return value

        try:
            future_a = executor.submit(lambda: overlapping_work(1))
            future_b = executor.submit(lambda: overlapping_work(2))
            assert future_a.result(timeout=5) == 1
            assert future_b.result(timeout=5) == 2
            assert max_seen >= 2
        finally:
            executor.close()

    def test_submit_from_pool_thread_runs_inline(self, _mock_rest_client):
        executor = MassiveRequestExecutor("test-key", OptionsStarterPlan())
        pool = ThreadPoolExecutor(max_workers=1)

        def nested():
            future = executor.submit(lambda: "inline")
            return future.result()

        try:
            assert pool.submit(nested).result() == "inline"
        finally:
            pool.shutdown(wait=True)
            executor.close()
