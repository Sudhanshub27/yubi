"""Coupon schedule generator tests (Invariants I01, I02, I11, I14)."""

from datetime import date, timedelta
from decimal import Decimal, localcontext
import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine.daycount import PRECISION, day_count_days
from bondengine.errors import ScheduleError, UnsupportedFrequencyError, ValidationError
from bondengine.schedule import add_months, generate_schedule, is_month_end
from bondengine.types import Bond, DayCount, Settlement


# ---------------------------------------------------------------------------
# Published / textbook fixtures (I01, I02)
# ---------------------------------------------------------------------------


def test_I01_I02_regular_semiannual_bond_and_settlement_filter():
    # Standard semi-annual fixed-rate bond (matches sample bonds.csv B001 structure)
    bond = Bond(
        bond_id="B001",
        face=Decimal("100"),
        coupon_rate=Decimal("0.0750"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2021, 3, 15),
        maturity_date=date(2031, 3, 15),
    )
    settlement = Settlement(settlement_date=date(2026, 12, 3))
    flows = generate_schedule(bond, settlement)

    # Expected coupon dates after 2026-12-03:
    # 2027-03-15, 2027-09-15, ..., 2031-03-15 (9 flows)
    expected_dates = [
        date(2027, 3, 15),
        date(2027, 9, 15),
        date(2028, 3, 15),
        date(2028, 9, 15),
        date(2029, 3, 15),
        date(2029, 9, 15),
        date(2030, 3, 15),
        date(2030, 9, 15),
        date(2031, 3, 15),
    ]
    assert [cf.payment_date for cf in flows] == expected_dates
    assert flows[0].accrual_start == date(2026, 9, 15)
    assert flows[-1].payment_date == bond.maturity_date
    assert all(cf.payment_date > settlement.settlement_date for cf in flows)
    assert all(cf.coupon_amount == Decimal("3.75") for cf in flows)
    assert sum(cf.principal_amount for cf in flows) == Decimal("100")
    assert flows[-1].principal_amount == Decimal("100")
    assert all(cf.principal_amount == Decimal("0") for cf in flows[:-1])


def test_I01_settlement_on_coupon_date_excludes_that_coupon():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2022, 6, 15),
        maturity_date=date(2025, 6, 15),
    )
    settlement = Settlement(settlement_date=date(2024, 6, 15))
    flows = generate_schedule(bond, settlement)
    assert [cf.payment_date for cf in flows] == [date(2024, 12, 15), date(2025, 6, 15)]
    assert flows[0].accrual_start == date(2024, 6, 15)


def test_I01_frequencies_1_2_4_12():
    for freq, expected_count in [(1, 2), (2, 4), (4, 8), (12, 24)]:
        bond = Bond(
            face=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=freq,
            day_count=DayCount.E_30_360,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
        )
        settlement = Settlement(settlement_date=date(2024, 1, 15))
        flows = generate_schedule(bond, settlement)
        assert len(flows) == expected_count
        expected_cpn = Decimal("1000") * Decimal("0.06") / Decimal(freq)
        assert all(cf.coupon_amount == expected_cpn for cf in flows)
        assert sum(cf.principal_amount for cf in flows) == Decimal("1000")


def test_I01_I02_end_of_month_feb29_and_june30():
    # Source: ICMA / QuantLib EOM schedule convention (maturity on Feb 29 leap day)
    # Annual maturity on 2028-02-29 -> 2024-02-29, 2025-02-28, 2026-02-28, 2027-02-28, 2028-02-29
    bond_annual = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
    )
    flows = generate_schedule(bond_annual, Settlement(date(2024, 2, 29)))
    assert [cf.payment_date for cf in flows] == [
        date(2025, 2, 28),
        date(2026, 2, 28),
        date(2027, 2, 28),
        date(2028, 2, 29),
    ]
    assert flows[0].accrual_start == date(2024, 2, 29)

    # Semi-annual maturity on 2029-06-30 (EOM) -> Dec dates must be Dec 31, not Dec 30!
    bond_semi_eom = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.0925"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2026, 12, 31),
        maturity_date=date(2029, 6, 30),
    )
    flows_semi = generate_schedule(bond_semi_eom, Settlement(date(2026, 12, 31)))
    assert [cf.payment_date for cf in flows_semi] == [
        date(2027, 6, 30),
        date(2027, 12, 31),
        date(2028, 6, 30),
        date(2028, 12, 31),
        date(2029, 6, 30),
    ]

    # Monthly bond on 31st hits Feb 29 in leap year 2024 and Feb 28 in 2025
    bond_monthly = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.12"),
        frequency=12,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 3, 31),
    )
    flows_m = generate_schedule(bond_monthly, Settlement(date(2024, 1, 31)))
    assert flows_m[0].payment_date == date(2024, 2, 29)
    assert flows_m[2].payment_date == date(2024, 4, 30)
    assert flows_m[12].payment_date == date(2025, 2, 28)
    assert flows_m[-1].payment_date == date(2025, 3, 31)

    # Explicit end_of_month=False keeps non-EOM day 28 even when maturity is 2025-02-28
    bond_no_eom = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2023, 8, 28),
        maturity_date=date(2025, 2, 28),
        end_of_month=False,
    )
    flows_no_eom = generate_schedule(bond_no_eom, Settlement(date(2023, 8, 28)))
    assert [cf.payment_date for cf in flows_no_eom] == [
        date(2024, 2, 28),
        date(2024, 8, 28),
        date(2025, 2, 28),
    ]


def test_I02_odd_first_coupon_short_implicit_and_explicit():
    # Implicit short first stub: issue 2024-03-01, maturity 2026-06-01, freq=2, 30/360
    # Backward quasi-start for first coupon (2024-06-01) is 2023-12-01.
    # Actual stub [2024-03-01, 2024-06-01] = 90/360 = 0.25 yrs (half of regular 0.5 yr period).
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 6, 1),
    )
    flows = generate_schedule(bond, Settlement(date(2024, 3, 1)))
    assert [cf.payment_date for cf in flows] == [
        date(2024, 6, 1),
        date(2024, 12, 1),
        date(2025, 6, 1),
        date(2025, 12, 1),
        date(2026, 6, 1),
    ]
    assert flows[0].is_odd is True
    assert flows[0].accrual_start == date(2024, 3, 1)
    assert flows[0].coupon_amount == Decimal("2.0")  # Half of regular 4.0 coupon
    assert all(not cf.is_odd and cf.coupon_amount == Decimal("4.0") for cf in flows[1:])


def test_I02_odd_first_coupon_long_explicit():
    # Source: SIFMA / Fabozzi long first coupon convention
    # Issue 2023-11-01, first_coupon_date 2024-06-01, maturity 2026-06-01, freq=2, 30/360
    # Full quasi-period [2023-12-01, 2024-06-01] (weight 1) + partial [2023-11-01, 2023-12-01] (30/180 = 1/6)
    # Regular coupon = 100 * 0.06 / 2 = 3.0; odd first coupon = 3.0 * (1 + 1/6) = 3.5
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2023, 11, 1),
        maturity_date=date(2026, 6, 1),
        first_coupon_date=date(2024, 6, 1),
    )
    flows = generate_schedule(bond, Settlement(date(2023, 11, 1)))
    assert flows[0].payment_date == date(2024, 6, 1)
    assert flows[0].is_odd is True
    assert abs(flows[0].coupon_amount - Decimal("3.5")) < Decimal("1e-50")
    assert all(not cf.is_odd and cf.coupon_amount == Decimal("3.0") for cf in flows[1:])


def test_I02_odd_last_coupon_short_and_long():
    # Short odd last coupon: issue 2024-01-15, last_coupon_date 2026-01-15, maturity 2026-04-15, freq=2, 30/360
    # Final stub [2026-01-15, 2026-04-15] is 3 months out of 6-month quasi-period [2026-01-15, 2026-07-15] -> 0.5 * regular
    bond_short_last = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 4, 15),
        last_coupon_date=date(2026, 1, 15),
    )
    flows_s = generate_schedule(bond_short_last, Settlement(date(2024, 1, 15)))
    assert [cf.payment_date for cf in flows_s] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
        date(2026, 4, 15),
    ]
    assert all(not cf.is_odd and cf.coupon_amount == Decimal("4.0") for cf in flows_s[:-1])
    assert flows_s[-1].is_odd is True
    assert flows_s[-1].coupon_amount == Decimal("2.0")
    assert flows_s[-1].principal_amount == Decimal("100")

    # Long odd last coupon: issue 2024-01-15, last_coupon_date 2025-07-15, maturity 2026-04-15, freq=2, 30/360
    # Final stub [2025-07-15, 2026-04-15] = 9 months = 1.5 * regular
    bond_long_last = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 4, 15),
        last_coupon_date=date(2025, 7, 15),
    )
    flows_l = generate_schedule(bond_long_last, Settlement(date(2024, 1, 15)))
    assert [cf.payment_date for cf in flows_l] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 4, 15),
    ]
    assert flows_l[-1].is_odd is True
    assert flows_l[-1].coupon_amount == Decimal("6.0")
    assert flows_l[-1].principal_amount == Decimal("100")


def test_I02_odd_first_and_last_and_single_period_and_feb29_stub():
    # Combined odd first and odd last coupons on same bond
    bond_both = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 4, 15),
        first_coupon_date=date(2024, 7, 15),
        last_coupon_date=date(2025, 7, 15),
        maturity_date=date(2025, 10, 15),
    )
    flows_both = generate_schedule(bond_both, Settlement(date(2024, 4, 15)))
    assert [cf.payment_date for cf in flows_both] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2025, 10, 15),
    ]
    assert [cf.is_odd for cf in flows_both] == [True, False, False, True]
    assert [cf.coupon_amount for cf in flows_both] == [
        Decimal("2.0"),
        Decimal("4.0"),
        Decimal("4.0"),
        Decimal("2.0"),
    ]

    # Single-period bond with explicit first_coupon_date == maturity_date
    bond_single = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 3, 1),
        first_coupon_date=date(2024, 6, 1),
        maturity_date=date(2024, 6, 1),
    )
    flows_single = generate_schedule(bond_single, Settlement(date(2024, 3, 1)))
    assert len(flows_single) == 1
    assert flows_single[0].is_odd is True
    assert flows_single[0].coupon_amount == Decimal("1.5")
    assert flows_single[0].principal_amount == Decimal("100")

    # Odd first coupon under ACT/ACT ISDA straddling Feb 29 leap day
    # Issue 2024-01-15, first coupon 2024-05-01, quasi-period [2023-11-01, 2024-05-01]
    # Stub [2024-01-15, 2024-05-01] = 107/366; Quasi [2023-11-01, 2024-05-01] = 61/365 + 121/366
    bond_leap_stub = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 5, 1),
    )
    flows_leap = generate_schedule(bond_leap_stub, Settlement(date(2024, 1, 15)))
    assert flows_leap[0].is_odd is True
    with localcontext() as ctx:
        ctx.prec = PRECISION
        expected_weight = (Decimal(107) / Decimal(366)) / (
            Decimal(61) / Decimal(365) + Decimal(121) / Decimal(366)
        )
        expected_cpn = Decimal("4") * expected_weight
        assert abs(flows_leap[0].coupon_amount - expected_cpn) < Decimal("1e-50")


def test_I02_zero_coupon_bond_schedule():
    bond = Bond(
        bond_id="B003",
        face=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=1,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 1, 10),
        maturity_date=date(2028, 1, 10),
    )
    flows = generate_schedule(bond, Settlement(date(2026, 12, 3)))
    assert [cf.payment_date for cf in flows] == [date(2027, 1, 10), date(2028, 1, 10)]
    assert all(cf.coupon_amount == Decimal("0") for cf in flows)
    assert sum(cf.principal_amount for cf in flows) == Decimal("100")


def test_I14_invalid_schedule_and_bond_inputs():
    # Frequency not in {1, 2, 4, 12}
    for bad_freq in (0, 3, 6, -2, True):
        with pytest.raises(UnsupportedFrequencyError):
            Bond(
                face=Decimal("100"),
                coupon_rate=Decimal("0.05"),
                frequency=bad_freq,  # type: ignore[arg-type]
                day_count=DayCount.ACT_365F,
                issue_date=date(2024, 1, 1),
                maturity_date=date(2026, 1, 1),
            )

    # issue_date >= maturity_date
    with pytest.raises(ValidationError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2026, 1, 1),
        )

    # face <= 0, coupon < 0, NaN/Inf
    with pytest.raises(ValidationError):
        Bond(
            face=Decimal("0"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )
    with pytest.raises(ValidationError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("NaN"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )

    # settlement >= maturity
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
    )
    with pytest.raises(ValidationError):
        generate_schedule(bond, Settlement(date(2026, 1, 1)))
    with pytest.raises(ValidationError):
        generate_schedule(bond, Settlement(date(2026, 6, 1)))

    # yield <= -frequency
    with pytest.raises(ValidationError):
        generate_schedule(bond, Settlement(date(2025, 1, 1), market_yield=Decimal("-2")))

    # Off-cycle first_coupon_date
    with pytest.raises(ScheduleError):
        bad_bond = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.US_30_360,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 6, 1),
            first_coupon_date=date(2024, 5, 10),
        )
        generate_schedule(bad_bond, Settlement(date(2024, 1, 15)))


def test_is_month_end_and_add_months_edges():
    assert is_month_end(date(2024, 2, 29)) is True
    assert is_month_end(date(2024, 2, 28)) is False
    assert is_month_end(date(2023, 2, 28)) is True
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, eom=True) == date(2026, 2, 28)
    assert add_months(date(2025, 2, 28), 36, eom=True) == date(2028, 2, 29)
    assert add_months(date(2025, 2, 28), 36, eom=False) == date(2028, 2, 28)


# ---------------------------------------------------------------------------
# Hypothesis property tests (derandomized per AGENTS.md)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=150)
@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)),
    span_days=st.integers(min_value=1, max_value=3650),
    settle_frac=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4, 12]),
    conv=st.sampled_from(list(DayCount)),
    face=st.decimals(min_value=Decimal("1"), max_value=Decimal("1000000"), places=2, allow_nan=False, allow_infinity=False),
    rate=st.decimals(min_value=Decimal("0"), max_value=Decimal("0.25"), places=4, allow_nan=False, allow_infinity=False),
)
def test_I01_I02_schedule_invariants_property(
    issue: date,
    span_days: int,
    settle_frac: float,
    freq: int,
    conv: DayCount,
    face: Decimal,
    rate: Decimal,
):
    maturity = issue + timedelta(days=span_days)
    settle_offset = int(span_days * settle_frac)
    settle_date = issue + timedelta(days=settle_offset)
    assume(settle_date < maturity)

    bond = Bond(
        face=face,
        coupon_rate=rate,
        frequency=freq,
        day_count=conv,
        issue_date=issue,
        maturity_date=maturity,
    )
    settlement = Settlement(settlement_date=settle_date)
    flows = generate_schedule(bond, settlement)

    # I01: non-empty, strictly increasing dates, last == maturity, all > settlement
    assert len(flows) >= 1
    dates = [cf.payment_date for cf in flows]
    assert all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
    assert dates[-1] == maturity
    assert all(d > settle_date for d in dates)
    assert all(cf.accrual_start < cf.accrual_end == cf.payment_date for cf in flows)
    assert all(flows[i].accrual_end == flows[i + 1].accrual_start for i in range(len(flows) - 1))

    # I02: principal sums to face; regular coupons equal face * rate / frequency; odd coupons handled explicitly
    assert sum(cf.principal_amount for cf in flows) == face
    assert all(cf.principal_amount == Decimal("0") for cf in flows[:-1])
    assert flows[-1].principal_amount == face
    with localcontext() as ctx:
        ctx.prec = PRECISION
        expected_reg = face * rate / Decimal(freq)
    for cf in flows:
        if not cf.is_odd:
            assert cf.coupon_amount == expected_reg
        elif rate > 0 and day_count_days(cf.accrual_start, cf.accrual_end, conv) > 0:
            assert cf.coupon_amount > Decimal("0")
        else:
            assert cf.coupon_amount == Decimal("0")

    # I11: determinism
    assert flows == generate_schedule(bond, settlement)

