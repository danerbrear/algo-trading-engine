"""
Position domain models for the algo trading engine.

This module contains the Position abstract base class, the OptionPosition
base for option holdings, and concrete position type implementations.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Optional, TYPE_CHECKING, cast
from abc import ABC, abstractmethod

from algo_trading_engine._internal.util.date_formats import DateFormats
from algo_trading_engine._internal.util.market_clock import market_time

if TYPE_CHECKING:
    from algo_trading_engine.dto import OptionBarDTO

# Import from common models
from algo_trading_engine.logging import get_logger
from algo_trading_engine.vo import Option, OptionChain
from algo_trading_engine.enums import BarTimeInterval, OptionType, StrategyType

_SPREAD_VALUE_TOLERANCE = 0.01
# Far ITM/OTM substitution caps at 90% of width; 100% is reserved for expiration.
_DEEP_ITM_INTRINSIC_FRACTION = 0.9


class Position(ABC):
    """
    Abstract base class for all position types.

    Shared holding attributes and mark-to-market behavior live here.
    Option-only fields and pricing belong on ``OptionPosition``.
    """

    def __init__(
        self,
        symbol: str,
        strategy_type: "StrategyType",
        entry_date: datetime,
        entry_price: float,
    ):
        self.symbol = symbol
        self.quantity = None
        self.strategy_type = strategy_type
        self.entry_date = entry_date
        self.entry_price = entry_price

    def __eq__(self, other) -> bool:
        """
        Check if two positions are equal based on shared holding attributes.

        Two positions are equal when type, symbol, strategy type, entry date,
        and exit date all match.
        """
        if not isinstance(other, Position) or type(other) is not type(self):
            return False

        return (
            self.symbol == other.symbol
            and self.strategy_type == other.strategy_type
            and self.entry_date == other.entry_date
            and getattr(self, "exit_date", None) == getattr(other, "exit_date", None)
        )

    def __str__(self) -> str:
        return f"{self.strategy_type.value} {self.symbol} @ {self.entry_price:.2f} x{self.quantity} (Open)"

    @abstractmethod
    def get_return_dollars(self, exit_price: float) -> float:
        """Calculate dollar return for this position."""

    @abstractmethod
    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark the position from quotes already stored on it."""

    @abstractmethod
    def max_profit(self) -> Optional[float]:
        """Calculate maximum profit for the position based on strategy type."""

    @abstractmethod
    def max_risk_dollars_per_contract(self) -> Optional[float]:
        """Dollar risk per contract for position sizing. Returns None for unlimited risk."""

    @abstractmethod
    def max_loss_per_share(self) -> Optional[float]:
        """Theoretical maximum loss per share (option price units) for risk/reward analysis."""

    def set_quantity(self, quantity: int):
        """Set the quantity for a position."""
        self.quantity = quantity

    def profit_target_hit(self, profit_target: float, exit_price: Optional[float]) -> bool:
        """Check if the profit target has been hit for a position."""
        return self._get_return(exit_price) >= profit_target if exit_price is not None else False

    def stop_loss_hit(self, stop_loss: float, exit_price: Optional[float]) -> bool:
        """Check if the stop loss has been hit for a position."""
        return self._get_return(exit_price) <= -stop_loss if exit_price is not None else False

    def is_expired(self, current_date: datetime) -> bool:
        """Whether this position expires on ``current_date``. Stock holdings do not expire."""
        del current_date
        return False

    def refresh_quotes(
        self,
        date: datetime,
        fetch_bar: Callable[..., object],
        *,
        timespan: BarTimeInterval = BarTimeInterval.DAY,
    ) -> bool:
        """Refresh stored quotes for this holding. Stock marks from the underlying."""
        del date, fetch_bar, timespan
        return True

    def stored_volumes(self) -> list[Optional[int]]:
        """Volumes stored on the quotes used to mark this position."""
        return []

    def realized_return_dollars(
        self,
        exit_price: float,
        date: datetime,
        *,
        underlying_price: Optional[float] = None,
    ) -> float:
        """Dollar P&L when closing on ``date``."""
        del date, underlying_price
        return self.get_return_dollars(exit_price)

    def get_days_held(self, current_date: datetime) -> int:
        """
        Calendar days from entry to ``current_date``; both are naive US/Eastern.
        Uses date-only comparison for trading day calculation.
        """
        if self.entry_date is None:
            raise ValueError("Entry date is not set")
        return (market_time(current_date).date() - market_time(self.entry_date).date()).days

    def risk_reward_ratio(self) -> Optional[float]:
        """
        Calculate the risk/reward ratio for the position.

        Returns:
            Risk/reward ratio (max_loss_per_share / max_profit), or None if either is unlimited or zero.

        Example:
            A ratio of 2.0 means you risk $2 to make $1.
            A ratio of 0.5 means you risk $0.50 to make $1.
        """
        max_profit_val = self.max_profit()
        max_loss_val = self.max_loss_per_share()

        # Can't calculate if either is unlimited
        if max_profit_val is None or max_loss_val is None:
            return None

        # Can't divide by zero
        if max_profit_val == 0:
            return None

        return max_loss_val / max_profit_val

    def expected_value(self, probability_of_profit: float) -> Optional[float]:
        """
        Calculate expected value given a probability of profit.

        Args:
            probability_of_profit: Probability of profit (0.0 to 1.0)

        Returns:
            Expected value per contract, or None if max profit/loss is unlimited.

        Example:
            If max_profit=$2.50, max_loss_per_share=$2.50, and PoP=0.70:
            EV = (2.50 × 0.70) - (2.50 × 0.30) = $1.00
        """
        if not 0 <= probability_of_profit <= 1:
            raise ValueError(f"probability_of_profit must be between 0 and 1, got {probability_of_profit}")

        max_profit_val = self.max_profit()
        max_loss_val = self.max_loss_per_share()

        # Can't calculate if either is unlimited
        if max_profit_val is None or max_loss_val is None:
            return None

        return (max_profit_val * probability_of_profit) - (max_loss_val * (1 - probability_of_profit))

    def get_return(self, exit_price: float) -> float:
        """Percentage return for this position."""
        return self._get_return(exit_price)

    @abstractmethod
    def _get_return(self, exit_price: float) -> float:
        """Calculate percentage return for this position."""


class OptionPosition(Position, ABC):
    """
    Abstract base for option holdings.

    Owns legs, expiration, strike, chain and bar exit pricing, and assignment.
    """

    def __init__(
        self,
        symbol: str,
        expiration_date: datetime,
        strategy_type: "StrategyType",
        strike_price: float,
        entry_date: datetime,
        entry_price: float,
        *,
        legs: Optional[list[Option]] = None,
    ):
        super().__init__(symbol, strategy_type, entry_date, entry_price)
        self.expiration_date = expiration_date
        self.strike_price = strike_price
        self.legs: list[Option] = legs if legs is not None else []

    def __eq__(self, other) -> bool:
        """
        Check if two option positions are equal.

        Two option positions are equal when shared holding attributes, strike,
        expiration, and legs all match.
        """
        if not super().__eq__(other) or not isinstance(other, OptionPosition):
            return False
        if self.strike_price != other.strike_price or self.expiration_date != other.expiration_date:
            return False
        if len(self.legs) != len(other.legs):
            return False
        return all(self_opt == other_opt for self_opt, other_opt in zip(self.legs, other.legs))

    def __str__(self) -> str:
        return (
            f"{self.strategy_type.value} {self.symbol} {self.strike_price} @ {self.entry_price:.2f} "
            f"x{self.quantity} (Open, expires {self.expiration_date.strftime(DateFormats.EXPIRATION)})"
        )

    @abstractmethod
    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price from option chain."""

    @abstractmethod
    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price from option bars."""

    @abstractmethod
    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """Get the return from assignment for a position at expiration."""

    def get_days_to_expiration(self, current_date: datetime) -> int:
        """Days from ``current_date`` to expiration; both are naive US/Eastern."""
        if self.expiration_date is None:
            raise ValueError("Expiration date is not set")
        return (market_time(self.expiration_date) - market_time(current_date)).days

    def is_expired(self, current_date: datetime) -> bool:
        """Whether this option position expires on ``current_date``."""
        return self.get_days_to_expiration(current_date) < 1

    def refresh_quotes(
        self,
        date: datetime,
        fetch_bar: Callable[..., object],
        *,
        timespan: BarTimeInterval = BarTimeInterval.DAY,
    ) -> bool:
        """Replace each leg's quote and timestamp with the current option bar."""
        if not self.legs:
            return True

        updated = True
        refreshed_legs: list[Option] = []
        for option in self.legs:
            try:
                bar = fetch_bar(self.symbol, option.ticker, date, timespan=timespan)
            except Exception as exc:
                get_logger().warning(f"Error refreshing {getattr(option, 'ticker', option)} on {date}: {exc}")
                refreshed_legs.append(option)
                updated = False
                continue
            if bar is None:
                get_logger().warning(f"No option bar for {getattr(option, 'ticker', option)} on {date.date()}")
                refreshed_legs.append(option)
                updated = False
                continue
            refreshed_legs.append(option.set_bar_data(cast("OptionBarDTO", bar)))
        self.legs = refreshed_legs
        return updated

    def stored_volumes(self) -> list[Optional[int]]:
        """Volumes stored on each option leg."""
        return [option.volume for option in self.legs]

    def realized_return_dollars(
        self,
        exit_price: float,
        date: datetime,
        *,
        underlying_price: Optional[float] = None,
    ) -> float:
        """Dollar P&L when closing on ``date``, using assignment when expired."""
        if self.is_expired(date):
            if underlying_price is None:
                raise ValueError(f"Underlying price not provided for position {self}")
            return self.get_return_dollars_from_assignment(underlying_price)
        return self.get_return_dollars(exit_price)


class SpreadPosition(OptionPosition, ABC):
    """
    Abstract base for two-leg option spread positions.

    Owns shared spread pricing logic: leg matching, robust exit value resolution,
    and exit price calculation from option chains or bars.
    """

    def spread_width(self) -> float:
        """Calculate the spread width (difference between strikes)."""
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread strategy requires 2 options in legs")

        atm_option, otm_option = self.legs
        return abs(atm_option.strike - otm_option.strike)

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark the spread from the current last_price on each leg."""
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        atm_option, otm_option = self.legs
        return self._resolve_spread_value(
            atm_option.last_price,
            otm_option.last_price,
            underlying_price,
        )

    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for a spread from option chain data."""
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        atm_option, otm_option = self.legs

        current_atm_option = current_option_chain.get_option_data_for_option(atm_option)
        current_otm_option = current_option_chain.get_option_data_for_option(otm_option)

        current_atm_price = current_atm_option.last_price if current_atm_option is not None else None
        current_otm_price = current_otm_option.last_price if current_otm_option is not None else None

        if current_atm_price is None or current_otm_price is None:
            get_logger().warning(
                "Missing current option data for {} or {}",
                str(atm_option),
                str(otm_option),
            )

        get_logger().debug(f"Current ATM price: {current_atm_price}, Current OTM price: {current_otm_price}")

        return self._resolve_spread_value(current_atm_price, current_otm_price, underlying_price)

    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for a spread from option bar data."""
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        atm_option, otm_option = self.legs

        if atm_bar is not None and not self._options_match(atm_bar, atm_option):
            raise ValueError(
                f"ATM bar doesn't match position ATM option. Expected: {atm_option.ticker} "
                f"(strike: {atm_option.strike}, exp: {atm_option.expiration}, "
                f"type: {atm_option.option_type.value}), Got: {atm_bar.ticker}"
            )

        if otm_bar is not None and not self._options_match(otm_bar, otm_option):
            raise ValueError(
                f"OTM bar doesn't match position OTM option. Expected: {otm_option.ticker} "
                f"(strike: {otm_option.strike}, exp: {otm_option.expiration}, "
                f"type: {otm_option.option_type.value}), Got: {otm_bar.ticker}"
            )

        current_atm_price = float(atm_bar.close_price) if atm_bar is not None else None
        current_otm_price = float(otm_bar.close_price) if otm_bar is not None else None

        get_logger().debug(f"Current ATM price: {current_atm_price}, Current OTM price: {current_otm_price}")

        return self._resolve_spread_value(current_atm_price, current_otm_price, underlying_price)

    def _options_match(self, option_bar: "OptionBarDTO", option: Option) -> bool:
        """Match an option bar to an option by ticker, or by expiration, strike, and type."""
        if option_bar.ticker == option.ticker:
            return True

        if option_bar.timestamp.date() != datetime.strptime(option.expiration, DateFormats.EXPIRATION).date():
            return False

        ticker = option_bar.ticker
        option_type_code = "C" if "C" in ticker else "P" if "P" in ticker else ""
        type_pos = ticker.find(option_type_code) if option_type_code else -1
        strike_str = ticker[type_pos + 1 :] if type_pos != -1 else ""
        if option_type_code != option.option_type.value or len(strike_str) < 8:
            return False

        try:
            strike_from_ticker = float(strike_str[:8]) / 1000
        except ValueError:
            return False
        return abs(strike_from_ticker - option.strike) < 0.001

    def _resolve_spread_value(
        self,
        atm_price: Optional[float],
        otm_price: Optional[float],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """
        Resolve a spread's exit value from leg prices, validating against [0, width].

        When leg prices are missing or produce an out-of-bound value, substitute the
        spread's intrinsic value only when the underlying is deeply ITM or OTM
        (beyond both strikes by at least one full spread width). Deep ITM is capped
        at 90% of width so full spread value is reserved for expiration.
        """
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        low_strike = min(leg.strike for leg in self.legs)
        high_strike = max(leg.strike for leg in self.legs)
        width = high_strike - low_strike

        raw_value = atm_price - otm_price if atm_price is not None and otm_price is not None else None
        if raw_value is not None and -_SPREAD_VALUE_TOLERANCE <= raw_value <= width + _SPREAD_VALUE_TOLERANCE:
            return raw_value

        if underlying_price is None:
            get_logger().warning(
                "Cannot resolve spread value for {} {}: raw={}, underlying unavailable",
                self.symbol,
                self.strategy_type.value,
                raw_value,
            )
            return None

        option_type = self.legs[0].option_type
        if option_type == OptionType.CALL:
            deeply_itm = underlying_price >= high_strike + width
            deeply_otm = underlying_price <= low_strike - width
        elif option_type == OptionType.PUT:
            deeply_itm = underlying_price <= low_strike - width
            deeply_otm = underlying_price >= high_strike + width
        else:
            raise ValueError(f"Unsupported option type for spread value resolution: {option_type}")

        if deeply_itm:
            capped_value = width * _DEEP_ITM_INTRINSIC_FRACTION
            get_logger().warning(
                "Garbage or missing spread leg data for {} {} (raw={}, strikes={}/{}, underlying={}); "
                "using deep ITM intrinsic value {} ({}% of width {})",
                self.symbol,
                self.strategy_type.value,
                raw_value,
                low_strike,
                high_strike,
                underlying_price,
                capped_value,
                int(_DEEP_ITM_INTRINSIC_FRACTION * 100),
                width,
            )
            return capped_value

        if deeply_otm:
            get_logger().warning(
                "Garbage or missing spread leg data for {} {} (raw={}, strikes={}/{}, underlying={}); "
                "using deep OTM intrinsic value 0.0",
                self.symbol,
                self.strategy_type.value,
                raw_value,
                low_strike,
                high_strike,
                underlying_price,
            )
            return 0.0

        get_logger().warning(
            "Cannot safely resolve spread value for {} {} near the money (raw={}, strikes={}/{}, underlying={})",
            self.symbol,
            self.strategy_type.value,
            raw_value,
            low_strike,
            high_strike,
            underlying_price,
        )
        return None


class CreditSpreadPosition(SpreadPosition):
    """Position for credit spread strategies (CALL_CREDIT_SPREAD, PUT_CREDIT_SPREAD)."""

    def get_return_dollars(self, exit_price: float) -> float:
        """
        Get the return in dollars for a credit spread position.
        For credit spreads: Initial Credit - Cost to Close
        """
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        # entry_price = net credit received when opening
        # exit_price = cost to close the position
        # Return = Credit received - Cost to close
        return (self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """
        Get the return from assignment for a credit spread position at expiration.

        For credit spreads:
        - Initial credit received is stored in entry_price
        - Maximum risk is the width of the spread minus the credit received
        - At expiration, we calculate the intrinsic value of our short and long legs
        """

        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        atm_option, otm_option = self.legs

        if self.strategy_type == StrategyType.CALL_CREDIT_SPREAD:
            # Short ATM call, Long OTM call
            short_strike = atm_option.strike  # ATM strike
            long_strike = otm_option.strike  # OTM strike (higher)

            # Calculate intrinsic values at expiration
            short_intrinsic = max(0, underlying_price - short_strike)
            long_intrinsic = max(0, underlying_price - long_strike)

            # Net P&L = Initial credit - Short leg cost + Long leg value
            net_pnl = self.entry_price - short_intrinsic + long_intrinsic

        elif self.strategy_type == StrategyType.PUT_CREDIT_SPREAD:
            # Short ATM put, Long OTM put
            short_strike = atm_option.strike  # ATM strike
            long_strike = otm_option.strike  # OTM strike (lower)

            # Calculate intrinsic values at expiration
            short_intrinsic = max(0, short_strike - underlying_price)
            long_intrinsic = max(0, long_strike - underlying_price)

            # Net P&L = Initial credit - Short leg cost + Long leg value
            net_pnl = self.entry_price - short_intrinsic + long_intrinsic

        else:
            raise ValueError(f"Invalid strategy type for CreditSpreadPosition: {self.strategy_type}")

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """
        Calculate maximum profit for credit spread.
        Max profit = net credit received
        """
        return self.entry_price

    def max_loss_per_share(self) -> Optional[float]:
        """
        Calculate maximum loss for credit spread.
        Max loss = spread width - net credit
        """
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Credit spread requires 2 options in legs")
        atm_option, otm_option = self.legs
        spread_width = abs(atm_option.strike - otm_option.strike)
        return spread_width - self.entry_price

    def max_risk_dollars_per_contract(self) -> float:
        """Max risk for credit spread = max loss per share × 100 (uses entry net credit)."""
        loss = self.max_loss_per_share()
        if loss is None:
            raise ValueError("Credit spread max loss per share is not defined")
        return float(loss) * 100

    def _get_return(self, exit_price: float) -> float:
        """
        Get the percentage return for a credit spread position.
        For credit spreads, calculate percentage return based on max risk.
        """
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class DebitSpreadPosition(SpreadPosition):
    """Position for debit spread strategies (CALL_DEBIT_SPREAD, PUT_DEBIT_SPREAD)."""

    def get_return_dollars(self, exit_price: float) -> float:
        """
        Get the return in dollars for a debit spread position.
        For debit spreads: Exit Value - Initial Debit
        """
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        # exit_price = current value of the spread
        # entry_price = debit paid when opening
        # Return = Exit value - Debit paid
        return (exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """
        Get the return from assignment for a debit spread position at expiration.

        For debit spreads:
        - Initial debit paid is stored in entry_price
        - At expiration, we calculate the intrinsic value of our long and short legs
        - P&L = Intrinsic Value - Debit Paid
        """

        if not self.legs or len(self.legs) != 2:
            raise ValueError("Spread options are not set")

        itm_option, otm_option = self.legs

        if self.strategy_type == StrategyType.CALL_DEBIT_SPREAD:
            # Long ITM call, Short OTM call
            long_strike = itm_option.strike  # ITM strike (lower)
            short_strike = otm_option.strike  # OTM strike (higher)

            # Calculate intrinsic values at expiration
            long_intrinsic = max(0, underlying_price - long_strike)
            short_intrinsic = max(0, underlying_price - short_strike)

            # Net P&L = Long leg value - Short leg cost - Initial debit
            # Spread value at expiration = long_intrinsic - short_intrinsic
            spread_value = long_intrinsic - short_intrinsic
            net_pnl = spread_value - self.entry_price

        elif self.strategy_type == StrategyType.PUT_DEBIT_SPREAD:
            # Long ITM put, Short OTM put
            long_strike = itm_option.strike  # ITM strike (higher)
            short_strike = otm_option.strike  # OTM strike (lower)

            # Calculate intrinsic values at expiration
            long_intrinsic = max(0, long_strike - underlying_price)
            short_intrinsic = max(0, short_strike - underlying_price)

            # Net P&L = Long leg value - Short leg cost - Initial debit
            spread_value = long_intrinsic - short_intrinsic
            net_pnl = spread_value - self.entry_price

        else:
            raise ValueError(f"Invalid strategy type for DebitSpreadPosition: {self.strategy_type}")

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """
        Calculate maximum profit for debit spread.
        Max profit = spread width - debit paid
        """
        if not self.legs or len(self.legs) != 2:
            raise ValueError("Debit spread requires 2 options in legs")
        itm_option, otm_option = self.legs
        spread_width = abs(itm_option.strike - otm_option.strike)
        return spread_width - self.entry_price

    def max_loss_per_share(self) -> Optional[float]:
        """
        Calculate maximum loss for debit spread.
        Max loss = debit paid
        """
        return self.entry_price

    def max_risk_dollars_per_contract(self) -> float:
        """Max risk for debit spread = premium paid per contract."""
        return self.entry_price * 100

    def _get_return(self, exit_price: float) -> float:
        """
        Get the percentage return for a debit spread position.
        For debit spreads, return is based on initial debit paid.
        """
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class LongCallPosition(OptionPosition):
    """Position for long call options."""

    def get_return_dollars(self, exit_price: float) -> float:
        """Get the return in dollars for a long call position."""
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        return (exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark a long call from the quote already stored on its leg."""
        del underlying_price
        if not self.legs or len(self.legs) != 1:
            raise ValueError("Long call requires 1 option in legs")
        return float(self.legs[0].last_price)

    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for long call from option chain."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Long call requires option data in legs")
        option = self.legs[0]
        current_option = current_option_chain.get_option_data_for_option(option)
        if current_option is None:
            return None
        return current_option.last_price

    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """For single leg, we only need one bar."""
        if atm_bar is None:
            return None
        return float(atm_bar.close_price)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """Get return from assignment for long call at expiration."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Long call requires option data in legs")
        option = self.legs[0]
        intrinsic = max(0, underlying_price - option.strike)
        net_pnl = intrinsic - self.entry_price

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """Unlimited upside for long call."""
        return None

    def max_loss_per_share(self) -> Optional[float]:
        """Max loss = premium paid."""
        return self.entry_price

    def max_risk_dollars_per_contract(self) -> float:
        """Max risk for long call = premium paid per contract."""
        return self.entry_price * 100

    def _get_return(self, exit_price: float) -> float:
        """Get the percentage return for a long call position."""
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class ShortCallPosition(OptionPosition):
    """Position for short call options."""

    def get_return_dollars(self, exit_price: float) -> float:
        """Get the return in dollars for a short call position."""
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        # For short options: credit received - cost to close
        return (self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark a short call from the quote already stored on its leg."""
        del underlying_price
        if not self.legs or len(self.legs) != 1:
            raise ValueError("Short call requires 1 option in legs")
        return float(self.legs[0].last_price)

    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for short call from option chain."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Short call requires option data in legs")
        option = self.legs[0]
        current_option = current_option_chain.get_option_data_for_option(option)
        if current_option is None:
            return None
        return current_option.last_price

    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """For single leg, we only need one bar."""
        if atm_bar is None:
            return None
        return float(atm_bar.close_price)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """Get return from assignment for short call at expiration."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Short call requires option data in legs")
        option = self.legs[0]
        intrinsic = max(0, underlying_price - option.strike)
        # For short: premium received - intrinsic value
        net_pnl = self.entry_price - intrinsic

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """Max profit = premium received."""
        return self.entry_price

    def max_loss_per_share(self) -> Optional[float]:
        """Unlimited risk for short call."""
        return None

    def max_risk_dollars_per_contract(self) -> Optional[float]:
        """Unlimited risk for short call."""
        return None

    def _get_return(self, exit_price: float) -> float:
        """Get the percentage return for a short call position."""
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class LongPutPosition(OptionPosition):
    """Position for long put options."""

    def get_return_dollars(self, exit_price: float) -> float:
        """Get the return in dollars for a long put position."""
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        return (exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark a long put from the quote already stored on its leg."""
        del underlying_price
        if not self.legs or len(self.legs) != 1:
            raise ValueError("Long put requires 1 option in legs")
        return float(self.legs[0].last_price)

    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for long put from option chain."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Long put requires option data in legs")
        option = self.legs[0]
        current_option = current_option_chain.get_option_data_for_option(option)
        if current_option is None:
            return None
        return current_option.last_price

    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """For single leg, we only need one bar."""
        if atm_bar is None:
            return None
        return float(atm_bar.close_price)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """Get return from assignment for long put at expiration."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Long put requires option data in legs")
        option = self.legs[0]
        intrinsic = max(0, option.strike - underlying_price)
        net_pnl = intrinsic - self.entry_price

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """Max profit if stock goes to 0."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Long put requires option data in legs")
        option = self.legs[0]
        return option.strike - self.entry_price

    def max_loss_per_share(self) -> Optional[float]:
        """Max loss = premium paid."""
        return self.entry_price

    def max_risk_dollars_per_contract(self) -> float:
        """Max risk for long put = premium paid per contract."""
        return self.entry_price * 100

    def _get_return(self, exit_price: float) -> float:
        """Get the percentage return for a long put position."""
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((exit_price * self.quantity * 100) - (self.entry_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class ShortPutPosition(OptionPosition):
    """Position for short put options."""

    def get_return_dollars(self, exit_price: float) -> float:
        """Get the return in dollars for a short put position."""
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        # For short options: credit received - cost to close
        return (self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        """Mark a short put from the quote already stored on its leg."""
        del underlying_price
        if not self.legs or len(self.legs) != 1:
            raise ValueError("Short put requires 1 option in legs")
        return float(self.legs[0].last_price)

    def exit_price_from_chain(
        self,
        current_option_chain: OptionChain,
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """Calculate current exit price for short put from option chain."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Short put requires option data in legs")
        option = self.legs[0]
        current_option = current_option_chain.get_option_data_for_option(option)
        if current_option is None:
            return None
        return current_option.last_price

    def calculate_exit_price_from_bars(
        self,
        atm_bar: Optional["OptionBarDTO"],
        otm_bar: Optional["OptionBarDTO"],
        underlying_price: Optional[float],
    ) -> Optional[float]:
        """For single leg, we only need one bar."""
        if atm_bar is None:
            return None
        return float(atm_bar.close_price)

    def get_return_dollars_from_assignment(self, underlying_price: float) -> float:
        """Get return from assignment for short put at expiration."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Short put requires option data in legs")
        option = self.legs[0]
        intrinsic = max(0, option.strike - underlying_price)
        # For short: premium received - intrinsic value
        net_pnl = self.entry_price - intrinsic

        if self.quantity is None:
            raise ValueError("Quantity is not set")

        return net_pnl * self.quantity * 100

    def max_profit(self) -> Optional[float]:
        """Max profit = premium received."""
        return self.entry_price

    def max_loss_per_share(self) -> Optional[float]:
        """Max loss if stock goes to 0."""
        if not self.legs or len(self.legs) == 0:
            raise ValueError("Short put requires option data in legs")
        option = self.legs[0]
        return option.strike - self.entry_price

    def max_risk_dollars_per_contract(self) -> Optional[float]:
        """Unlimited risk for short put."""
        return None

    def _get_return(self, exit_price: float) -> float:
        """Get the percentage return for a short put position."""
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        return ((self.entry_price * self.quantity * 100) - (exit_price * self.quantity * 100)) / (
            self.entry_price * self.quantity * 100
        )


class LongStockPosition(Position):
    """Long shares of the underlying. Quantity is share count, not contracts."""

    def get_return_dollars(self, exit_price: float) -> float:
        if self.quantity is None:
            raise ValueError("Quantity is not set")
        return (exit_price - self.entry_price) * self.quantity

    def exit_price_from_leg_quotes(self, underlying_price: Optional[float]) -> Optional[float]:
        return underlying_price

    def max_profit(self) -> Optional[float]:
        return None

    def max_loss_per_share(self) -> Optional[float]:
        return self.entry_price

    def max_risk_dollars_per_contract(self) -> float:
        """Dollar risk for one share."""
        return self.entry_price

    def _get_return(self, exit_price: float) -> float:
        if self.quantity is None or exit_price is None:
            raise ValueError("Quantity is not set")
        if self.entry_price == 0:
            raise ValueError("Entry price is not set")
        return (exit_price - self.entry_price) / self.entry_price


_POSITION_CLASSES: dict[StrategyType, type[Position]] = {
    StrategyType.CALL_CREDIT_SPREAD: CreditSpreadPosition,
    StrategyType.PUT_CREDIT_SPREAD: CreditSpreadPosition,
    StrategyType.CALL_DEBIT_SPREAD: DebitSpreadPosition,
    StrategyType.PUT_DEBIT_SPREAD: DebitSpreadPosition,
    StrategyType.LONG_CALL: LongCallPosition,
    StrategyType.SHORT_CALL: ShortCallPosition,
    StrategyType.LONG_PUT: LongPutPosition,
    StrategyType.SHORT_PUT: ShortPutPosition,
    StrategyType.LONG_STOCK: LongStockPosition,
}


def create_position(
    symbol: str,
    strategy_type: "StrategyType",
    entry_date: datetime,
    entry_price: float,
    *,
    expiration_date: Optional[datetime] = None,
    strike_price: Optional[float] = None,
    legs: Optional[list[Option]] = None,
) -> Position:
    """
    Factory function to create appropriate Position subclass based on strategy_type.

    Args:
        symbol: Stock symbol
        strategy_type: Type of strategy (from StrategyType enum)
        entry_date: Date position was entered
        entry_price: Price at entry
        expiration_date: Option expiration date; required for option strategies
        strike_price: Strike price; required for option strategies
        legs: List of Option objects for the position

    Returns:
        Position: Appropriate Position subclass instance

    Raises:
        ValueError: If strategy type is unknown, or an option strategy is missing expiration or strike
    """
    position_class = _POSITION_CLASSES.get(strategy_type)
    if position_class is None:
        raise ValueError(f"Unknown strategy type: {strategy_type}")
    if issubclass(position_class, OptionPosition):
        if expiration_date is None or strike_price is None:
            raise ValueError("Option positions require expiration_date and strike_price")
        return position_class(
            symbol,
            expiration_date,
            strategy_type,
            strike_price,
            entry_date,
            entry_price=entry_price,
            legs=legs,
        )
    return position_class(symbol, strategy_type, entry_date, entry_price)
