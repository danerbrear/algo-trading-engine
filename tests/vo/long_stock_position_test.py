from datetime import datetime

from algo_trading_engine.enums import StrategyType
from algo_trading_engine.vo import LongStockPosition, OptionPosition, create_position


def _stock_position() -> LongStockPosition:
    position = create_position(
        symbol="SPY",
        strategy_type=StrategyType.LONG_STOCK,
        entry_date=datetime(2026, 6, 1),
        entry_price=100.0,
    )
    assert isinstance(position, LongStockPosition)
    position.set_quantity(10)
    return position


class TestLongStockPosition:
    def test_create_position_returns_long_stock(self):
        position = _stock_position()
        assert position.strategy_type == StrategyType.LONG_STOCK
        assert not isinstance(position, OptionPosition)
        assert not hasattr(position, "legs")
        assert position.stored_volumes() == []

    def test_return_dollars_are_per_share(self):
        position = _stock_position()
        assert position.get_return_dollars(110.0) == 100.0

    def test_does_not_expire(self):
        position = _stock_position()
        assert position.is_expired(datetime(2026, 6, 1)) is False
        assert position.is_expired(datetime(2026, 12, 1)) is False

    def test_exit_price_is_underlying(self):
        position = _stock_position()
        assert position.exit_price_from_leg_quotes(105.5) == 105.5

    def test_max_risk_is_share_price(self):
        position = _stock_position()
        assert position.max_risk_dollars_per_contract() == 100.0

    def test_has_no_option_bar_pricing(self):
        position = _stock_position()
        assert not hasattr(position, "calculate_exit_price_from_bars")
        assert not hasattr(position, "exit_price_from_chain")
        assert not hasattr(position, "get_return_dollars_from_assignment")
