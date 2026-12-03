"""Day-count conventions: 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA."""

import calendar
from datetime import date, datetime
from decimal import Decimal, localcontext

from bondengine.errors import ValidationError
from bondengine.types import DayCount, parse_day_count

# Reference path precision >= 50 per INVARIANTS.md; isolated via localcontext().
PRECISION = 64


def _validate_period(start: date, end: date) -> None:
    if not isinstance(start, date) or isinstance(start, datetime):
        raise ValidationError(f"start must be datetime.date, got {type(start).__name__}")
    if not isinstance(end, date) or isinstance(end, datetime):
        raise ValidationError(f"end must be datetime.date, got {type(end).__name__}")
    if start > end:
        raise ValidationError(f"start date ({start}) must be <= end date ({end})")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _days_30_360_us(start: date, end: date) -> int:
    """30/360 US (SIFMA / NASD / MSRB Rule G-33 with February EOM adjustment)."""
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    d1_feb_eom = _is_last_day_of_feb(start)
    d2_feb_eom = _is_last_day_of_feb(end)

    if d1_feb_eom and d2_feb_eom:
        d2 = 30
    if d1_feb_eom:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _days_30e_360(start: date, end: date) -> int:
    """30E/360 (Eurobond basis / ISDA 2006 Section 4.16(g))."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def day_count_days(start: date, end: date, convention: DayCount | str) -> int:
    """Return day count numerator between start and end under the convention."""
    _validate_period(start, end)
    conv = parse_day_count(convention)
    if start == end:
        return 0
    if conv is DayCount.US_30_360:
        return _days_30_360_us(start, end)
    if conv is DayCount.E_30_360:
        return _days_30e_360(start, end)
    return (end - start).days


def year_fraction(start: date, end: date, convention: DayCount | str) -> Decimal:
    """Reference Decimal year fraction (prec >= 50) between start and end."""
    _validate_period(start, end)
    conv = parse_day_count(convention)
    if start == end:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = PRECISION
        if conv is DayCount.US_30_360:
            return Decimal(_days_30_360_us(start, end)) / Decimal(360)
        if conv is DayCount.E_30_360:
            return Decimal(_days_30e_360(start, end)) / Decimal(360)
        if conv is DayCount.ACT_360:
            return Decimal((end - start).days) / Decimal(360)
        if conv is DayCount.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        # DayCount.ACT_ACT_ISDA: split across calendar years using 365 / 366 per year.
        total = Decimal("0")
        for year in range(start.year, end.year + 1):
            seg_start = max(start, date(year, 1, 1))
            seg_end = min(end, date(year + 1, 1, 1))
            days = (seg_end - seg_start).days
            if days > 0:
                denom = 366 if calendar.isleap(year) else 365
                total += Decimal(days) / Decimal(denom)
        return total


def year_fraction_float(start: date, end: date, convention: DayCount | str) -> float:
    """Fast IEEE-754 float64 year fraction between start and end."""
    _validate_period(start, end)
    conv = parse_day_count(convention)
    if start == end:
        return 0.0

    if conv is DayCount.US_30_360:
        return _days_30_360_us(start, end) / 360.0
    if conv is DayCount.E_30_360:
        return _days_30e_360(start, end) / 360.0
    if conv is DayCount.ACT_360:
        return (end - start).days / 360.0
    if conv is DayCount.ACT_365F:
        return (end - start).days / 365.0

    total = 0.0
    for year in range(start.year, end.year + 1):
        seg_start = max(start, date(year, 1, 1))
        seg_end = min(end, date(year + 1, 1, 1))
        days = (seg_end - seg_start).days
        if days > 0:
            denom = 366.0 if calendar.isleap(year) else 365.0
            total += days / denom
    return total

