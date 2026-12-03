"""Coupon schedule generator (backward from maturity, EOM, odd first/last stubs)."""

import calendar
from datetime import date
from decimal import Decimal, localcontext

from bondengine.daycount import PRECISION, year_fraction
from bondengine.errors import ScheduleError, ValidationError
from bondengine.types import Bond, CashFlow, DayCount, Settlement


def is_month_end(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Shift date d by an integer number of months, honoring end-of-month if eom=True."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if eom else min(d.day, last_day)
    return date(year, month, day)


def _odd_first_weight(
    start: date,
    end: date,
    step_months: int,
    eom: bool,
    day_count: DayCount,
) -> tuple[Decimal, bool]:
    """Compute quasi-coupon weight for an initial period [start, end] stepping backward from end."""
    q_end = end
    weight = Decimal("0")
    j = 1
    with localcontext() as ctx:
        ctx.prec = PRECISION
        while True:
            q_start = add_months(end, -j * step_months, eom=eom)
            if q_start > start:
                weight += Decimal("1")
                q_end = q_start
                j += 1
            elif q_start == start:
                weight += Decimal("1")
                return weight, (j > 1)
            else:
                num = year_fraction(start, q_end, day_count)
                den = year_fraction(q_start, q_end, day_count)
                weight += num / den
                return weight, True


def _odd_last_weight(
    start: date,
    end: date,
    step_months: int,
    eom: bool,
    day_count: DayCount,
) -> tuple[Decimal, bool]:
    """Compute quasi-coupon weight for a final period [start, end] stepping forward from start."""
    q_start = start
    weight = Decimal("0")
    j = 1
    with localcontext() as ctx:
        ctx.prec = PRECISION
        while True:
            q_end = add_months(start, j * step_months, eom=eom)
            if q_end < end:
                weight += Decimal("1")
                q_start = q_end
                j += 1
            elif q_end == end:
                weight += Decimal("1")
                return weight, (j > 1)
            else:
                num = year_fraction(q_start, end, day_count)
                den = year_fraction(q_start, q_end, day_count)
                weight += num / den
                return weight, True


def _build_full_periods(bond: Bond) -> list[tuple[date, date, Decimal, bool]]:
    """Build all (accrual_start, accrual_end, coupon_weight, is_odd) periods from issue to maturity."""
    step = 12 // bond.frequency
    anchor = bond.last_coupon_date if bond.last_coupon_date is not None else bond.maturity_date
    eom = is_month_end(anchor) if bond.end_of_month is None else bond.end_of_month

    periods: list[tuple[date, date, Decimal, bool]] = []

    # Single-period bond when first_coupon_date == maturity_date or last_coupon_date == issue_date.
    if bond.first_coupon_date == bond.maturity_date:
        weight, is_odd = _odd_first_weight(
            bond.issue_date, bond.maturity_date, step, eom, bond.day_count
        )
        return [(bond.issue_date, bond.maturity_date, weight, is_odd)]

    if bond.last_coupon_date == bond.issue_date:
        weight, is_odd = _odd_last_weight(
            bond.issue_date, bond.maturity_date, step, eom, bond.day_count
        )
        return [(bond.issue_date, bond.maturity_date, weight, is_odd)]

    # Generate regular coupon dates backward from anchor down to target_start.
    target_start = bond.first_coupon_date if bond.first_coupon_date is not None else bond.issue_date
    desc_dates = [anchor]
    k = 1
    while True:
        prev_date = add_months(anchor, -k * step, eom=eom)
        if prev_date > target_start:
            desc_dates.append(prev_date)
            k += 1
        elif prev_date == target_start:
            desc_dates.append(prev_date)
            break
        else:
            if bond.first_coupon_date is not None:
                raise ScheduleError(
                    f"first_coupon_date ({bond.first_coupon_date}) does not align with "
                    f"regular backward schedule from {anchor}"
                )
            break

    reg_dates = list(reversed(desc_dates))

    # Leading stub (explicit first_coupon_date or implicit short first period).
    if reg_dates[0] > bond.issue_date:
        weight, is_odd = _odd_first_weight(
            bond.issue_date, reg_dates[0], step, eom, bond.day_count
        )
        periods.append((bond.issue_date, reg_dates[0], weight, is_odd))

    # Regular coupon periods.
    for i in range(len(reg_dates) - 1):
        periods.append((reg_dates[i], reg_dates[i + 1], Decimal("1"), False))

    # Trailing stub (explicit last_coupon_date).
    if bond.last_coupon_date is not None:
        weight, is_odd = _odd_last_weight(
            bond.last_coupon_date, bond.maturity_date, step, eom, bond.day_count
        )
        periods.append((bond.last_coupon_date, bond.maturity_date, weight, is_odd))

    return periods


def generate_schedule(bond: Bond, settlement: Settlement | None = None) -> tuple[CashFlow, ...]:
    """Generate coupon and principal cash flows strictly after settlement_date."""
    if settlement is not None:
        if settlement.settlement_date >= bond.maturity_date:
            raise ValidationError(
                f"settlement_date ({settlement.settlement_date}) must be < maturity_date ({bond.maturity_date})"
            )
        if settlement.market_yield is not None and settlement.market_yield <= -bond.frequency:
            raise ValidationError(
                f"market_yield ({settlement.market_yield}) must be > -frequency ({-bond.frequency})"
            )

    periods = _build_full_periods(bond)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        regular_coupon = bond.face * bond.coupon_rate / Decimal(bond.frequency)
        flows: list[CashFlow] = []
        last_idx = len(periods) - 1
        for idx, (start, end, weight, is_odd) in enumerate(periods):
            if settlement is not None and end <= settlement.settlement_date:
                continue
            coupon = Decimal("0") if bond.coupon_rate == 0 else regular_coupon * weight
            principal = bond.face if idx == last_idx else Decimal("0")
            flows.append(
                CashFlow(
                    accrual_start=start,
                    accrual_end=end,
                    payment_date=end,
                    coupon_amount=coupon,
                    principal_amount=principal,
                    is_odd=is_odd,
                )
            )
    return tuple(flows)

