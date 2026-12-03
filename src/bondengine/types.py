"""Core immutable domain types for the bond pricing engine."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
import math

from bondengine.errors import (
    ScheduleError,
    UnknownDayCountError,
    UnsupportedFrequencyError,
    ValidationError,
)

SUPPORTED_FREQUENCIES: frozenset[int] = frozenset({1, 2, 4, 12})


class DayCount(str, Enum):
    """Supported day-count conventions."""

    US_30_360 = "30/360"
    E_30_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT"


_DAY_COUNT_ALIASES: dict[str, DayCount] = {
    "30/360": DayCount.US_30_360,
    "30/360 US": DayCount.US_30_360,
    "30/360_US": DayCount.US_30_360,
    "30/360 (US)": DayCount.US_30_360,
    "30/360 (US BOND BASIS)": DayCount.US_30_360,
    "30U/360": DayCount.US_30_360,
    "US 30/360": DayCount.US_30_360,
    "BOND BASIS": DayCount.US_30_360,
    "30E/360": DayCount.E_30_360,
    "30E/360 EUROBOND": DayCount.E_30_360,
    "EUROBOND": DayCount.E_30_360,
    "ACT/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACTUAL/365F": DayCount.ACT_365F,
    "ACT/365 FIXED": DayCount.ACT_365F,
    "ACTUAL/365 FIXED": DayCount.ACT_365F,
    "ACT/ACT": DayCount.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT (ISDA)": DayCount.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL": DayCount.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL ISDA": DayCount.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL (ISDA)": DayCount.ACT_ACT_ISDA,
}


def parse_day_count(value: DayCount | str) -> DayCount:
    """Normalize a string or DayCount enum into a canonical DayCount."""
    if isinstance(value, DayCount):
        return value
    if not isinstance(value, str):
        raise UnknownDayCountError(f"Unknown day-count convention: {value!r}")
    normalized = " ".join(value.strip().upper().split())
    if normalized in _DAY_COUNT_ALIASES:
        return _DAY_COUNT_ALIASES[normalized]
    raise UnknownDayCountError(f"Unknown day-count convention: {value!r}")


def _to_decimal(value: Decimal | int | str | float, field_name: str) -> Decimal:
    """Convert numeric input to a finite Decimal, rejecting NaN/Inf and bools."""
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be numeric, got bool")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValidationError(f"{field_name} is not a valid decimal: {value!r}") from exc
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field_name} must be finite, got {value!r}")
        dec = Decimal(str(value))
    else:
        raise ValidationError(f"{field_name} must be Decimal, int, str, or float, got {type(value).__name__}")

    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {value!r}")
    return dec


def _validate_date(value: date, field_name: str) -> date:
    """Ensure value is a calendar date (not a datetime)."""
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValidationError(f"{field_name} must be datetime.date, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Bond:
    """Immutable specification of a fixed-rate or zero-coupon bullet bond."""

    face: Decimal
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    issue_date: date
    maturity_date: date
    bond_id: str = ""
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    end_of_month: bool | None = None

    def __post_init__(self) -> None:
        face_dec = _to_decimal(self.face, "face")
        if face_dec <= 0:
            raise ValidationError(f"face must be > 0, got {face_dec}")
        object.__setattr__(self, "face", face_dec)

        rate_dec = _to_decimal(self.coupon_rate, "coupon_rate")
        if rate_dec < 0:
            raise ValidationError(f"coupon_rate must be >= 0, got {rate_dec}")
        object.__setattr__(self, "coupon_rate", rate_dec)

        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int):
            raise UnsupportedFrequencyError(f"frequency must be an int in {sorted(SUPPORTED_FREQUENCIES)}, got {self.frequency!r}")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise UnsupportedFrequencyError(f"frequency must be in {sorted(SUPPORTED_FREQUENCIES)}, got {self.frequency}")

        dc = parse_day_count(self.day_count)
        object.__setattr__(self, "day_count", dc)

        issue = _validate_date(self.issue_date, "issue_date")
        maturity = _validate_date(self.maturity_date, "maturity_date")
        if issue >= maturity:
            raise ValidationError(f"issue_date ({issue}) must be < maturity_date ({maturity})")

        if self.first_coupon_date is not None:
            first_cpn = _validate_date(self.first_coupon_date, "first_coupon_date")
            if not (issue < first_cpn <= maturity):
                raise ScheduleError(
                    f"first_coupon_date ({first_cpn}) must satisfy issue_date ({issue}) < first_coupon_date <= maturity_date ({maturity})"
                )

        if self.last_coupon_date is not None:
            last_cpn = _validate_date(self.last_coupon_date, "last_coupon_date")
            if not (issue <= last_cpn < maturity):
                raise ScheduleError(
                    f"last_coupon_date ({last_cpn}) must satisfy issue_date ({issue}) <= last_coupon_date < maturity_date ({maturity})"
                )

        if self.first_coupon_date is not None and self.last_coupon_date is not None:
            if self.first_coupon_date > self.last_coupon_date:
                raise ScheduleError(
                    f"first_coupon_date ({self.first_coupon_date}) must be <= last_coupon_date ({self.last_coupon_date})"
                )

        if self.end_of_month is not None and not isinstance(self.end_of_month, bool):
            raise ValidationError(f"end_of_month must be bool or None, got {type(self.end_of_month).__name__}")


@dataclass(frozen=True)
class Settlement:
    """Immutable settlement parameters for pricing or yield calculation."""

    settlement_date: date
    market_yield: Decimal | None = None
    clean_price: Decimal | None = None

    def __post_init__(self) -> None:
        _validate_date(self.settlement_date, "settlement_date")

        if self.market_yield is not None:
            yld = _to_decimal(self.market_yield, "market_yield")
            object.__setattr__(self, "market_yield", yld)

        if self.clean_price is not None:
            px = _to_decimal(self.clean_price, "clean_price")
            if px <= 0:
                raise ValidationError(f"clean_price must be > 0, got {px}")
            object.__setattr__(self, "clean_price", px)


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled bond cash flow (coupon and/or principal)."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal
    is_odd: bool = False

    @property
    def total_amount(self) -> Decimal:
        """Total cash flow amount (coupon + principal)."""
        return self.coupon_amount + self.principal_amount

