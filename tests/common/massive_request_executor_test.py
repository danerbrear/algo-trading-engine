"""Tests for MassiveRequestExecutor and plan-based rate limiting."""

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
