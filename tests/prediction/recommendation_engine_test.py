from datetime import datetime, timezone
from typing import Any, Callable, Sequence, cast
from unittest.mock import MagicMock, patch

import pytest

from algo_trading_engine.database.decision_store import JsonDecisionStore, generate_decision_id
from algo_trading_engine.dto import DecisionResponseDTO, ProposedPositionRequestDTO
from algo_trading_engine._internal.trade.recommendation_engine import InteractiveStrategyRecommender
from algo_trading_engine._internal.trade.capital_manager import CapitalManager
from algo_trading_engine.enums import StrategyType
from algo_trading_engine.strategy import Strategy
from algo_trading_engine.vo import Option, Position
from algo_trading_engine.vo import create_position


class _UnloadedUniverseStrategy(Strategy):
    """Strategy whose universe has symbols but no loaded bars."""

    universe_set = ["SPY"]

    def __init__(self) -> None:
        super().__init__()
        self.on_new_date_called = False

    def on_new_date(
        self,
        date: datetime,
        positions: tuple[Position, ...],
        add_position: Callable[[Position], None],
        remove_position: Strategy.RemovePositionCallback,
    ) -> None:
        del date, positions, add_position, remove_position
        self.on_new_date_called = True

    def on_end(
        self,
        positions: Sequence[Position],
        remove_position: Strategy.RemovePositionCallback,
        date: datetime,
    ) -> None:
        del positions, remove_position, date


def _stub_universe_close(strategy: MagicMock, close: float = 500) -> None:
    frame = MagicMock()
    frame.loc.__getitem__.return_value = {"Close": close}
    frame.empty = False
    strategy.universe.symbols = ["SPY"]
    strategy.universe.frame.return_value = frame


def _make_option(symbol: str, strike: float, expiration: str, opt_type: str, last: float, volume: int = 100) -> Option:
    return Option.from_dict(
        {
            "symbol": symbol,
            "ticker": symbol,
            "timestamp": datetime(2025, 8, 8),
            "strike": strike,
            "expiration": expiration,
            "type": opt_type,
            "last_price": last,
            "bid": last - 0.1,
            "ask": last + 0.1,
            "volume": volume,
        }
    )


def test_store_append_and_read(tmp_path):
    store = JsonDecisionStore(base_dir=str(tmp_path))
    date = datetime(2025, 8, 8)
    legs = (_make_option("OPT1", 500, "2025-09-06", "call", 2.0), _make_option("OPT2", 505, "2025-09-06", "call", 1.0))
    proposal = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.CALL_CREDIT_SPREAD,
        legs=legs,
        credit=1.1,
        width=5.0,
        probability_of_profit=0.6,
        confidence=0.65,
        expiration_date="2025-09-06",
        created_at=date.isoformat(),
    )
    rec_id = generate_decision_id(proposal, date.isoformat())
    record = DecisionResponseDTO(
        id=rec_id,
        proposal=proposal,
        decided_at=date.isoformat(),
        rationale="test",
        quantity=1,
        entry_price=proposal.credit,
    )
    store.append_decision(record)
    open_positions = store.get_open_positions(symbol="SPY", strategy_type=StrategyType.CALL_CREDIT_SPREAD)
    assert len(open_positions) == 1
    assert open_positions[0].id == rec_id


def test_different_strategies_produce_distinct_decision_ids(tmp_path):
    """Two strategies with identical proposals except strategy_name must get different IDs."""
    date = datetime(2025, 8, 8)
    legs = (_make_option("OPT1", 500, "2025-09-06", "put", 2.0), _make_option("OPT2", 495, "2025-09-06", "put", 1.0))

    def _shared_proposal(strategy_name: str) -> ProposedPositionRequestDTO:
        symbol: str = "SPY"
        strategy_type: StrategyType = StrategyType.PUT_CREDIT_SPREAD
        credit: float = 1.0
        width: float = 5.0
        probability_of_profit: float = 0.7
        confidence: float = 0.7
        expiration_date: str = "2025-09-06"
        created_at: str = date.isoformat()
        return ProposedPositionRequestDTO(
            symbol=symbol,
            strategy_type=strategy_type,
            legs=legs,
            credit=credit,
            width=width,
            probability_of_profit=probability_of_profit,
            confidence=confidence,
            expiration_date=expiration_date,
            created_at=created_at,
            strategy_name=strategy_name,
        )

    proposal_a = _shared_proposal("credit_spread")
    proposal_b = _shared_proposal("velocity_momentum")
    id_a = generate_decision_id(proposal_a, date.isoformat())
    id_b = generate_decision_id(proposal_b, date.isoformat())
    assert id_a != id_b, "IDs must differ when strategy_name differs"
    store = JsonDecisionStore(base_dir=str(tmp_path))
    store.append_decision(
        DecisionResponseDTO(
            id=id_a, proposal=proposal_a, decided_at=date.isoformat(), rationale="a", quantity=1, entry_price=1.0
        )
    )
    store.append_decision(
        DecisionResponseDTO(
            id=id_b, proposal=proposal_b, decided_at=date.isoformat(), rationale="b", quantity=1, entry_price=1.0
        )
    )
    assert len(store.get_open_positions()) == 2


def test_recommender_open_accept(tmp_path):
    atm_option = _make_option("A", 500, "2025-09-06", "put", 2.0)
    otm_option = _make_option("B", 495, "2025-09-06", "put", 1.0)
    strategy = MagicMock()
    _stub_universe_close(strategy)
    date = datetime(2025, 8, 8)
    mock_class = type("CreditSpreadStrategy", (), {})
    cast(Any, strategy).__class__ = mock_class
    from algo_trading_engine.vo import create_position

    def mock_on_new_date(date_arg, positions, add_position, _remove_position):
        if len(positions) == 0:
            position = create_position(
                symbol="SPY",
                expiration_date=datetime(2025, 9, 6),
                strategy_type=StrategyType.PUT_CREDIT_SPREAD,
                strike_price=500.0,
                entry_date=date_arg,
                entry_price=1.05,
                legs=[atm_option, otm_option],
            )
            position.set_quantity(1)
            add_position(position)

    strategy.on_new_date = mock_on_new_date
    store = JsonDecisionStore(base_dir=str(tmp_path))
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)
    recommender.run(date)
    opens = store.get_open_positions()
    assert len(opens) == 1


def test_recommender_close_accept(tmp_path):
    legs = (
        _make_option("A", 500, "2025-09-06", "call", 2.0, 500),
        _make_option("B", 505, "2025-09-06", "call", 1.0, 500),
    )
    proposal = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.CALL_CREDIT_SPREAD,
        legs=legs,
        credit=1.0,
        width=5.0,
        probability_of_profit=0.6,
        confidence=0.6,
        expiration_date="2025-09-06",
        created_at=datetime(2025, 7, 1).isoformat(),
        strategy_name="credit_spread",
    )
    decided_at = datetime(2025, 7, 1, 15, 0, tzinfo=timezone.utc).isoformat()
    rec_id = generate_decision_id(proposal, decided_at)
    record = DecisionResponseDTO(
        id=rec_id, proposal=proposal, decided_at=decided_at, rationale="init", quantity=1, entry_price=1.0
    )
    store = JsonDecisionStore(base_dir=str(tmp_path))
    store.append_decision(record)
    strategy = MagicMock()
    _stub_universe_close(strategy)
    mock_class = type("CreditSpreadStrategy", (), {})
    cast(Any, strategy).__class__ = mock_class
    from algo_trading_engine.vo import create_position

    def mock_on_new_date(date_arg, positions, _add_position, remove_position):
        if len(positions) > 0:
            for position in positions:
                remove_position(date_arg, position, 0.5, None, None)

    strategy.on_new_date = mock_on_new_date
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    rec_engine = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)
    rec_engine.run(datetime(2025, 8, 8))
    open_positions = store.get_open_positions()
    assert len(open_positions) == 0


def test_recommender_open_calls_on_add_position_success(tmp_path):
    """on_add_position_success is called after an accepted open recommendation."""
    atm_option = _make_option("A", 500, "2025-09-06", "put", 2.0)
    otm_option = _make_option("B", 495, "2025-09-06", "put", 1.0)
    strategy = MagicMock()
    _stub_universe_close(strategy)
    date = datetime(2025, 8, 8)
    mock_class = type("CreditSpreadStrategy", (), {})
    cast(Any, strategy).__class__ = mock_class
    created_position = create_position(
        symbol="SPY",
        expiration_date=datetime(2025, 9, 6),
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        strike_price=500.0,
        entry_date=date,
        entry_price=1.05,
        legs=[atm_option, otm_option],
    )
    created_position.set_quantity(1)

    def mock_on_new_date(_date_arg, positions, add_position, _remove_position):
        if len(positions) == 0:
            add_position(created_position)

    strategy.on_new_date = mock_on_new_date
    store = JsonDecisionStore(base_dir=str(tmp_path))
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)
    recommender.run(date)
    strategy.on_add_position_success.assert_called_once_with(created_position)


def test_recommender_close_calls_on_remove_position_success(tmp_path):
    """on_remove_position_success is called after an accepted close recommendation."""
    legs = (
        _make_option("A", 500, "2025-09-06", "call", 2.0, 500),
        _make_option("B", 505, "2025-09-06", "call", 1.0, 500),
    )
    proposal = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.CALL_CREDIT_SPREAD,
        legs=legs,
        credit=1.0,
        width=5.0,
        probability_of_profit=0.6,
        confidence=0.6,
        expiration_date="2025-09-06",
        created_at=datetime(2025, 7, 1).isoformat(),
        strategy_name="credit_spread",
    )
    decided_at = datetime(2025, 7, 1, 15, 0, tzinfo=timezone.utc).isoformat()
    rec_id = generate_decision_id(proposal, decided_at)
    record = DecisionResponseDTO(
        id=rec_id, proposal=proposal, decided_at=decided_at, rationale="init", quantity=1, entry_price=1.0
    )
    store = JsonDecisionStore(base_dir=str(tmp_path))
    store.append_decision(record)
    strategy = MagicMock()
    _stub_universe_close(strategy)
    mock_class = type("CreditSpreadStrategy", (), {})
    cast(Any, strategy).__class__ = mock_class
    close_date = datetime(2025, 8, 8)

    def mock_on_new_date(date_arg, positions, _add_position, remove_position):
        for position in positions:
            remove_position(date_arg, position, 0.5, 500.0, [200, 300])

    strategy.on_new_date = mock_on_new_date
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)
    recommender.run(close_date)
    strategy.on_remove_position_success.assert_called_once()
    call_args = strategy.on_remove_position_success.call_args
    assert call_args[0][0] == close_date
    assert call_args[0][2] == 0.5
    assert call_args[0][3] == 500.0
    assert call_args[0][4] == [200, 300]


def test_strategy_b_ignores_strategy_a_open_position(tmp_path):
    """Strategy B must not see open positions that belong to Strategy A.

    Seed the store with an open position created by 'credit_spread' strategy,
    then run the recommender with a 'velocity_momentum' strategy and verify
    that on_new_date receives an empty positions tuple.
    """
    legs_a = (
        _make_option("A_ATM", 500, "2025-09-06", "put", 2.0),
        _make_option("A_OTM", 495, "2025-09-06", "put", 1.0),
    )
    proposal_a = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        legs=legs_a,
        credit=1.0,
        width=5.0,
        probability_of_profit=0.7,
        confidence=0.7,
        expiration_date="2025-09-06",
        created_at=datetime(2025, 7, 1).isoformat(),
        strategy_name="credit_spread",
    )
    decided_at_a = datetime(2025, 7, 1, 15, 0, tzinfo=timezone.utc).isoformat()
    record_a = DecisionResponseDTO(
        id=generate_decision_id(proposal_a, decided_at_a),
        proposal=proposal_a,
        decided_at=decided_at_a,
        rationale="strategy_a_open",
        quantity=1,
        entry_price=1.0,
    )
    store = JsonDecisionStore(base_dir=str(tmp_path))
    store.append_decision(record_a)
    assert len(store.get_open_positions()) == 1
    strategy_b = MagicMock()
    _stub_universe_close(strategy_b)
    date = datetime(2025, 8, 8)
    cast(Any, strategy_b).__class__ = type("VelocitySignalMomentumStrategy", (), {})
    received_positions = []

    def mock_on_new_date(_date_arg, positions, _add_position, _remove_position):
        received_positions.extend(positions)

    strategy_b.on_new_date = mock_on_new_date
    allocations_config = {
        "strategies": {"velocity_momentum": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}
    }
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy_b, store, capital_manager, auto_yes=True)
    recommender.run(date)
    assert received_positions == []


def test_strategy_sees_its_own_open_position(tmp_path):
    """Strategy A must see its own open positions during execution."""
    legs = (_make_option("A_ATM", 500, "2025-09-06", "put", 2.0), _make_option("A_OTM", 495, "2025-09-06", "put", 1.0))
    proposal = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        legs=legs,
        credit=1.0,
        width=5.0,
        probability_of_profit=0.7,
        confidence=0.7,
        expiration_date="2025-09-06",
        created_at=datetime(2025, 7, 1).isoformat(),
        strategy_name="credit_spread",
    )
    decided_at = datetime(2025, 7, 1, 15, 0, tzinfo=timezone.utc).isoformat()
    record = DecisionResponseDTO(
        id=generate_decision_id(proposal, decided_at),
        proposal=proposal,
        decided_at=decided_at,
        rationale="own_position",
        quantity=1,
        entry_price=1.0,
    )
    store = JsonDecisionStore(base_dir=str(tmp_path))
    store.append_decision(record)
    strategy_a = MagicMock()
    _stub_universe_close(strategy_a)
    date = datetime(2025, 8, 8)
    cast(Any, strategy_a).__class__ = type("CreditSpreadStrategy", (), {})
    received_positions = []

    def mock_on_new_date(_date_arg, positions, _add_position, _remove_position):
        received_positions.extend(positions)

    strategy_a.on_new_date = mock_on_new_date
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy_a, store, capital_manager, auto_yes=True)
    recommender.run(date)
    assert len(received_positions) == 1


def test_get_exit_price_from_user_prompts_uses_leg_prices_as_defaults(tmp_path):
    """Enter accepts the quote already stored on each leg."""
    atm_option = _make_option("SPY_500P", 500, "2025-09-06", "put", 2.0)
    otm_option = _make_option("SPY_495P", 495, "2025-09-06", "put", 1.0)
    position = create_position(
        symbol="SPY",
        expiration_date=datetime(2025, 9, 6),
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        strike_price=500.0,
        entry_date=datetime(2025, 8, 1),
        entry_price=1.05,
        legs=[atm_option, otm_option],
    )
    position.set_quantity(1)
    strategy = MagicMock()
    store = JsonDecisionStore(base_dir=str(tmp_path))
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=False)
    with patch("algo_trading_engine._internal.trade.recommendation_engine.input", side_effect=["", ""]):
        result = recommender._get_exit_price_from_user_prompts(position, datetime(2025, 8, 8))
    assert result is not None
    assert abs(result - 1.0) < 1e-06
    strategy.get_current_option_bar.assert_not_called()


def test_get_exit_price_from_user_prompts_accepts_custom_leg_prices(tmp_path):
    """Typed prices replace the quotes stored on the legs."""
    atm_option = _make_option("SPY_500P", 500, "2025-09-06", "put", 2.0)
    otm_option = _make_option("SPY_495P", 495, "2025-09-06", "put", 1.0)
    position = create_position(
        symbol="SPY",
        expiration_date=datetime(2025, 9, 6),
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        strike_price=500.0,
        entry_date=datetime(2025, 8, 1),
        entry_price=1.05,
        legs=[atm_option, otm_option],
    )
    position.set_quantity(1)
    strategy = MagicMock()
    store = JsonDecisionStore(base_dir=str(tmp_path))
    allocations_config = {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}
    capital_manager = CapitalManager(allocations_config, store)
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=False)
    with patch("algo_trading_engine._internal.trade.recommendation_engine.input", side_effect=["1.5", "0.75"]):
        result = recommender._get_exit_price_from_user_prompts(position, datetime(2025, 8, 8))
    assert result is not None
    assert abs(result - 0.75) < 1e-06


def test_position_from_decision_converts_utc_instant_to_eastern_entry_date(tmp_path):
    """Decision records store UTC instants; the position's entry date is naive US/Eastern.

    01:30 UTC on Dec 9 is 20:30 Eastern on Dec 8, so the position was entered on the 8th.
    """
    legs = (_make_option("A", 500, "2025-12-19", "put", 2.0), _make_option("B", 495, "2025-12-19", "put", 1.0))
    decided_at = datetime(2025, 12, 9, 1, 30, tzinfo=timezone.utc).isoformat()
    proposal = ProposedPositionRequestDTO(
        symbol="SPY",
        strategy_type=StrategyType.PUT_CREDIT_SPREAD,
        legs=legs,
        credit=1.0,
        width=5.0,
        probability_of_profit=0.7,
        confidence=0.7,
        expiration_date="2025-12-19",
        created_at=decided_at,
        strategy_name="credit_spread",
    )
    record = DecisionResponseDTO(
        id=generate_decision_id(proposal, decided_at),
        proposal=proposal,
        decided_at=decided_at,
        rationale="evening",
        quantity=1,
        entry_price=1.0,
    )
    store = JsonDecisionStore(base_dir=str(tmp_path))
    strategy = type("CreditSpreadStrategy", (MagicMock,), {})()
    capital_manager = CapitalManager(
        {"strategies": {"credit_spread": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}}, store
    )
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)

    position = recommender._position_from_decision(record)

    assert position.entry_date == datetime(2025, 12, 8, 20, 30)
    assert position.get_days_held(datetime(2025, 12, 9, 10, 0)) == 1


def test_run_raises_when_universe_has_no_data(tmp_path):
    """A strategy with no loaded bars must raise instead of returning."""
    strategy = _UnloadedUniverseStrategy()
    store = JsonDecisionStore(base_dir=str(tmp_path))
    capital_manager = CapitalManager(
        {"strategies": {"_unloadeduniversestrategy": {"allocated_capital": 10000.0, "max_risk_percentage": 0.05}}},
        store,
    )
    recommender = InteractiveStrategyRecommender(strategy, store, capital_manager, auto_yes=True)

    with pytest.raises(Exception, match="[Nn]o data"):
        recommender.run(datetime(2025, 8, 8))

    assert strategy.on_new_date_called is False
