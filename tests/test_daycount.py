"""Day-count convention tests (Invariant I03, I11, I14)."""

from datetime import date, timedelta
from decimal import Decimal, localcontext
import pytest
from hypothesis import given, settings, strategies as st

from bondengine.daycount import (
    PRECISION,
    day_count_days,
    parse_day_count,
    year_fraction,
    year_fraction_float,
)
from bondengine.errors import UnknownDayCountError, ValidationError
from bondengine.types import DayCount


# ---------------------------------------------------------------------------
# Published reference fixtures (I03)
# ---------------------------------------------------------------------------


def test_I03_30_360_us_published_examples():
    # Source: MSRB Rule G-33 / SIFMA US Bond Basis & Wikipedia "Day count convention" (30/360 US)
    # 1. Standard semi-annual period: 2021-03-15 to 2021-09-15 -> 180/360 = 0.5
    assert day_count_days(date(2021, 3, 15), date(2021, 9, 15), DayCount.US_30_360) == 180
    assert year_fraction(date(2021, 3, 15), date(2021, 9, 15), "30/360") == Decimal("0.5")

    # 2. D1=31 and D2=31 -> both become 30: 2024-01-31 to 2024-03-31 -> 60/360
    assert day_count_days(date(2024, 1, 31), date(2024, 3, 31), "30/360 US") == 60
    with localcontext() as ctx:
        ctx.prec = PRECISION
        assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "30/360") == Decimal(60) / Decimal(360)

    # 3. D1=30, D2=31 -> D2 becomes 30: 2024-04-30 to 2024-05-31 -> 30/360
    assert day_count_days(date(2024, 4, 30), date(2024, 5, 31), DayCount.US_30_360) == 30

    # 4. D1=29 (non-Feb), D2=31 -> D2 stays 31: 2024-03-29 to 2024-05-31 -> 62/360
    assert day_count_days(date(2024, 3, 29), date(2024, 5, 31), DayCount.US_30_360) == 62

    # 5. Feb EOM rule (leap year): 2024-02-29 (last day of Feb) to 2024-08-31 -> D1=30, D2=30 -> 180/360
    assert day_count_days(date(2024, 2, 29), date(2024, 8, 31), DayCount.US_30_360) == 180
    assert year_fraction(date(2024, 2, 29), date(2024, 8, 31), DayCount.US_30_360) == Decimal("0.5")

    # 6. Feb EOM to Feb EOM across leap boundary: 2023-02-28 to 2024-02-29 -> D1=30, D2=30 -> 360/360 = 1
    assert day_count_days(date(2023, 2, 28), date(2024, 2, 29), DayCount.US_30_360) == 360
    assert year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCount.US_30_360) == Decimal("1")

    # 7. Feb EOM non-leap to Mar 1: 2023-02-28 -> D1=30, D2=1 -> 1 day
    assert day_count_days(date(2023, 2, 28), date(2023, 3, 1), DayCount.US_30_360) == 1

    # 8. Feb 28 inside leap year 2024 is NOT last day of Feb: 2024-02-28 to 2024-03-01 -> 3 days
    assert day_count_days(date(2024, 2, 28), date(2024, 3, 1), DayCount.US_30_360) == 3
    # Whereas 2024-02-29 IS last day of Feb -> 1 day
    assert day_count_days(date(2024, 2, 29), date(2024, 3, 1), DayCount.US_30_360) == 1


def test_I03_30e_360_published_examples():
    # Source: ISDA 2006 Definitions Section 4.16(g) / ICMA Rule 251 (30E/360 Eurobond basis)
    # 1. D1=29, D2=31 -> D2 becomes 30 unconditionally -> 61 days (differs from 30/360 US)
    assert day_count_days(date(2024, 3, 29), date(2024, 5, 31), DayCount.E_30_360) == 61

    # 2. No Feb EOM rule: 2024-02-29 to 2024-08-31 -> D1=29, D2=30 -> 181 days
    assert day_count_days(date(2024, 2, 29), date(2024, 8, 31), "30E/360") == 181

    # 3. 2023-02-28 to 2024-02-29 -> D1=28, D2=29 -> 361 days
    assert day_count_days(date(2023, 2, 28), date(2024, 2, 29), DayCount.E_30_360) == 361

    # 4. 2024-01-31 to 2024-03-31 -> D1=30, D2=30 -> 60/360
    with localcontext() as ctx:
        ctx.prec = PRECISION
        assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "30E/360") == Decimal(60) / Decimal(360)


def test_I03_act_360_published_examples():
    # Source: ISDA 2006 Definitions Section 4.16(e) (Actual/360)
    # 2024-01-01 to 2024-07-01 includes Feb 29 (182 actual days)
    assert day_count_days(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_360) == 182
    with localcontext() as ctx:
        ctx.prec = PRECISION
        assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), "ACT/360") == Decimal(182) / Decimal(360)
        # Non-leap 2023-01-01 to 2023-07-01 (181 days)
        assert year_fraction(date(2023, 1, 1), date(2023, 7, 1), "ACT/360") == Decimal(181) / Decimal(360)
        # Full leap year 2024-01-01 to 2025-01-01 -> 366/360
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/360") == Decimal(366) / Decimal(360)


def test_I03_act_365f_published_examples():
    # Source: ISDA 2006 Definitions Section 4.16(d) (Actual/365 Fixed)
    # Full non-leap year 2023 -> 365/365 = 1
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCount.ACT_365F) == Decimal("1")
    with localcontext() as ctx:
        ctx.prec = PRECISION
        # Full leap year 2024 -> 366/365 (> 1)
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365F") == Decimal(366) / Decimal(365)
        # Straddling Feb 29, 2024: 2024-02-28 to 2024-03-01 -> 2/365
        assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), "ACT/365F") == Decimal(2) / Decimal(365)


def test_I03_act_act_isda_published_examples():
    # Source: ISDA 2006 Definitions Section 4.16(b) & OpenGamma "Interest Rate Instruments and Market Conventions Guide"
    with localcontext() as ctx:
        ctx.prec = PRECISION
        # 1. Within non-leap year: 2003-05-01 to 2003-11-01 -> 184/365
        yf = year_fraction(date(2003, 5, 1), date(2003, 11, 1), DayCount.ACT_ACT_ISDA)
        assert yf == Decimal(184) / Decimal(365)

        # 2. Straddling non-leap (2003) and leap (2004): 2003-11-01 to 2004-05-01 -> 61/365 + 121/366
        yf_cross = year_fraction(date(2003, 11, 1), date(2004, 5, 1), "ACT/ACT ISDA")
        expected_cross = Decimal(61) / Decimal(365) + Decimal(121) / Decimal(366)
        assert abs(yf_cross - expected_cross) < Decimal("1e-50")

        # 3. Multi-year straddling leap year (ISDA EMU / OpenGamma canonical example): 2003-07-01 to 2005-07-01
        #    184/365 (2003) + 366/366 (2004) + 181/365 (2005) == 2.0
        yf_multi = year_fraction(date(2003, 7, 1), date(2005, 7, 1), "ACT/ACT")
        assert abs(yf_multi - Decimal("2")) < Decimal("1e-50")

        # 4. Full leap year 2024-01-01 to 2025-01-01 -> 366/366 = 1
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT") == Decimal("1")

        # 5. Straddling Feb 29 inside leap year: 2024-02-28 to 2024-03-01 -> 2/366
        yf_feb29 = year_fraction(date(2024, 2, 28), date(2024, 3, 1), "ACT/ACT")
        assert abs(yf_feb29 - Decimal(2) / Decimal(366)) < Decimal("1e-50")

        # 6. Century leap-year rules: 1900 (non-leap, 365) vs 2000 (leap, 366)
        assert abs(year_fraction(date(1900, 2, 28), date(1900, 3, 1), "ACT/ACT") - Decimal(1) / Decimal(365)) < Decimal("1e-50")
        assert abs(year_fraction(date(2000, 2, 28), date(2000, 3, 1), "ACT/ACT") - Decimal(2) / Decimal(366)) < Decimal("1e-50")
        assert year_fraction(date(1900, 1, 1), date(1901, 1, 1), "ACT/ACT") == Decimal("1")
        assert year_fraction(date(2000, 1, 1), date(2001, 1, 1), "ACT/ACT") == Decimal("1")


def test_I03_zero_length_period_and_precision():
    for conv in DayCount:
        d = date(2024, 2, 29)
        assert year_fraction(d, d, conv) == Decimal("0")
        assert year_fraction_float(d, d, conv) == 0.0
        assert day_count_days(d, d, conv) == 0

    # Reference Decimal precision >= 50 digits
    yf = year_fraction(date(2024, 1, 1), date(2024, 1, 2), DayCount.ACT_ACT_ISDA)
    assert isinstance(yf, Decimal)
    assert len(str(yf)) > 50


def test_I14_daycount_validation():
    with pytest.raises(UnknownDayCountError):
        parse_day_count("UNKNOWN/360")
    with pytest.raises(UnknownDayCountError):
        year_fraction(date(2024, 1, 1), date(2024, 6, 1), "30/365")
    with pytest.raises(ValidationError):
        year_fraction(date(2024, 6, 1), date(2024, 1, 1), DayCount.ACT_365F)
    with pytest.raises(ValidationError):
        year_fraction_float(date(2024, 6, 1), date(2024, 1, 1), DayCount.ACT_365F)


# ---------------------------------------------------------------------------
# Property tests (Hypothesis, derandomized per AGENTS.md)
# ---------------------------------------------------------------------------

_DATE_ST = st.dates(min_value=date(1990, 1, 1), max_value=date(2050, 12, 31))
_CONV_ST = st.sampled_from(list(DayCount))


@settings(derandomize=True, max_examples=200)
@given(d1=_DATE_ST, delta=st.integers(min_value=0, max_value=3650), conv=_CONV_ST)
def test_I03_year_fraction_monotonic_and_float_parity(d1: date, delta: int, conv: DayCount):
    d2 = d1 + timedelta(days=delta)
    yf_dec = year_fraction(d1, d2, conv)
    yf_flt = year_fraction_float(d1, d2, conv)
    assert yf_dec >= Decimal("0")
    assert yf_flt >= 0.0
    if delta == 0:
        assert yf_dec == Decimal("0")
    else:
        assert yf_dec > Decimal("0")
    assert abs(float(yf_dec) - yf_flt) <= 1e-14


@settings(derandomize=True, max_examples=200)
@given(
    d1=_DATE_ST,
    delta1=st.integers(min_value=0, max_value=1500),
    delta2=st.integers(min_value=0, max_value=1500),
)
def test_I03_act_daycounts_additive(d1: date, delta1: int, delta2: int):
    dm = d1 + timedelta(days=delta1)
    d2 = dm + timedelta(days=delta2)
    for conv in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        with localcontext() as ctx:
            ctx.prec = PRECISION
            lhs = year_fraction(d1, d2, conv)
            rhs = year_fraction(d1, dm, conv) + year_fraction(dm, d2, conv)
            assert abs(lhs - rhs) < Decimal("1e-50")


@settings(derandomize=True, max_examples=100)
@given(d1=_DATE_ST, delta=st.integers(min_value=1, max_value=1500), conv=_CONV_ST)
def test_I11_daycount_deterministic(d1: date, delta: int, conv: DayCount):
    d2 = d1 + timedelta(days=delta)
    assert year_fraction(d1, d2, conv) == year_fraction(d1, d2, conv)
    assert year_fraction_float(d1, d2, conv) == year_fraction_float(d1, d2, conv)

