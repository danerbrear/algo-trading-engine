from datetime import datetime

from algo_trading_engine.enums import OptionType, StrategyType
from algo_trading_engine.vo import (
    CreditSpreadPosition,
    DebitSpreadPosition,
    LongCallPosition,
    LongPutPosition,
    LongStockPosition,
    OptionPosition,
    ShortCallPosition,
    ShortPutPosition,
    SpreadPosition,
    create_position,
)
from algo_trading_engine.vo import Option


def _spread_legs() -> list[Option]:
    return [
        Option(
            ticker="O:SPY250930P00666000",
            timestamp=datetime(2025, 9, 22, 17, 6, 46),
            symbol="SPY",
            strike=666.0,
            expiration="2025-09-30",
            option_type=OptionType.PUT,
            last_price=5.18,
        ),
        Option(
            ticker="O:SPY250930P00657000",
            timestamp=datetime(2025, 9, 22, 17, 6, 46),
            symbol="SPY",
            strike=657.0,
            expiration="2025-09-30",
            option_type=OptionType.PUT,
            last_price=1.93,
        ),
    ]


class TestOptionPositionHierarchy:
    def test_option_strategies_create_option_positions(self):
        option_types = (
            StrategyType.CALL_CREDIT_SPREAD,
            StrategyType.PUT_CREDIT_SPREAD,
            StrategyType.CALL_DEBIT_SPREAD,
            StrategyType.PUT_DEBIT_SPREAD,
            StrategyType.LONG_CALL,
            StrategyType.SHORT_CALL,
            StrategyType.LONG_PUT,
            StrategyType.SHORT_PUT,
        )
        for strategy_type in option_types:
            position = create_position(
                symbol="SPY",
                strategy_type=strategy_type,
                entry_date=datetime(2025, 9, 22),
                entry_price=2.35,
                expiration_date=datetime(2025, 9, 30),
                strike_price=666.0,
                legs=_spread_legs() if "spread" in strategy_type.value else _spread_legs()[:1],
            )
            assert isinstance(position, OptionPosition)

    def test_spread_and_single_leg_classes_extend_option_position(self):
        assert issubclass(SpreadPosition, OptionPosition)
        assert issubclass(CreditSpreadPosition, OptionPosition)
        assert issubclass(DebitSpreadPosition, OptionPosition)
        assert issubclass(LongCallPosition, OptionPosition)
        assert issubclass(ShortCallPosition, OptionPosition)
        assert issubclass(LongPutPosition, OptionPosition)
        assert issubclass(ShortPutPosition, OptionPosition)
        assert not issubclass(LongStockPosition, OptionPosition)

    def test_option_position_requires_expiration_and_strike(self):
        try:
            create_position(
                symbol="SPY",
                strategy_type=StrategyType.LONG_CALL,
                entry_date=datetime(2025, 9, 22),
                entry_price=2.35,
            )
        except ValueError as exc:
            assert "expiration_date and strike_price" in str(exc)
        else:
            raise AssertionError("Expected ValueError for missing option fields")

    def test_option_position_owns_legs(self):
        legs = _spread_legs()
        position = create_position(
            symbol="SPY",
            strategy_type=StrategyType.PUT_CREDIT_SPREAD,
            entry_date=datetime(2025, 9, 22),
            entry_price=2.35,
            expiration_date=datetime(2025, 9, 30),
            strike_price=666.0,
            legs=legs,
        )
        assert isinstance(position, OptionPosition)
        assert position.legs == legs
        assert position.stored_volumes() == [None, None]
        position.legs = legs[:1]
        assert position.legs == legs[:1]

    def test_realized_return_uses_assignment_when_expired(self):
        position = create_position(
            symbol="SPY",
            strategy_type=StrategyType.PUT_CREDIT_SPREAD,
            entry_date=datetime(2025, 9, 22),
            entry_price=2.35,
            expiration_date=datetime(2025, 9, 30),
            strike_price=666.0,
            legs=_spread_legs(),
        )
        position.set_quantity(1)
        assert isinstance(position, OptionPosition)
        assigned = position.realized_return_dollars(
            0.0,
            datetime(2025, 9, 30),
            underlying_price=670.0,
        )
        assert assigned == position.get_return_dollars_from_assignment(670.0)
