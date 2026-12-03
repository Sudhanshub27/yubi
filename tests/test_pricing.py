"""Pricing, accrued interest, duration, and convexity tests (I04-I07, I09-I11, I14)."""

from datetime import date, timedelta
from decimal import Decimal, localcontext
import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine.daycount import PRECISION, day_count_days
from bondengine.errors import ValidationError
from bondengine.pricing import (
    accrued_interest,
    clean_price_from_yield,
    convexity,
    dirty_price_from_yield,
    modified_duration,
    price_from_yield,
    round_output,
)
from bondengine.schedule import generate_schedule
from bondengine.types import Bond, DayCount, Settlement


# ---------------------------------------------------------------------------
# Published fixtures & invariant unit tests (I04 - I07, I09, I10)
# ---------------------------------------------------------------------------


def test_I04_par_bond_on_coupon_date():
    # Source: Fabozzi "Bond Markets, Analysis, and Strategies" (par bond theorem)
    for freq in (1, 2, 4, 12):
        for dc in DayCount:
            bond = Bond(
                face=Decimal("100"),
                coupon_rate=Decimal("0.075"),
                frequency=freq,
                day_count=dc,
                issue_date=date(2022, 3, 15),
                maturity_date=date(2028, 3, 15),
            )
            # Settle on issue date and on a subsequent coupon date
            for settle_dt in (date(2022, 3, 15), date(2025, 3, 15)):
                res = price_from_yield(bond, Settlement(settle_dt, market_yield=Decimal("0.075")))
                assert res.accrued_interest == Decimal("0")
                assert abs(res.clean_price - Decimal("100")) < Decimal("1e-10")
                assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-10")


def test_I04_published_discount_bond_fixture():
    # Source: CFA Institute / Fabozzi standard semi-annual pricing formula
    # 5-year 6% semi-annual bond, face 100, priced on coupon date at 8% YTM:
    # PV = sum_{k=1..10} 3 * 1.04^(-k) + 100 * 1.04^(-10) = 91.88910422...
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2022, 1, 15),
        maturity_date=date(2027, 1, 15),
    )
    res = price_from_yield(bond, Settlement(date(2022, 1, 15), market_yield=Decimal("0.08")))
    with localcontext() as ctx:
        ctx.prec = PRECISION
        r = Decimal("0.04")
        expected = Decimal("3") * (Decimal("1") - (Decimal("1") + r) ** -10) / r + Decimal("100") * (Decimal("1") + r) ** -10
        assert abs(res.clean_price - expected) < Decimal("1e-50")
    assert round_output(res.clean_price, 6) == Decimal("91.889104")


def test_I04_off_coupon_street_convention_fixture():
    # Source: MSRB Rule G-33 / SIA Street Convention worked calculation
    # Semi-annual 8% 30/360 US bond, face 100, prev=2024-03-15, next=2024-09-15, mat=2026-09-15
    # Settlement 2024-05-15 -> A=60, E=180, w = 1 - 60/180 = 2/3, accrued = 4 * (60/180) = 4/3
    # At y = 0.06 (r = 0.03), N = 5 remaining flows at t = 2/3, 5/3, 8/3, 11/3, 14/3
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2021, 9, 15),
        maturity_date=date(2026, 9, 15),
    )
    res = price_from_yield(bond, Settlement(date(2024, 5, 15), market_yield=Decimal("0.06")))
    with localcontext() as ctx:
        ctx.prec = PRECISION
        w = Decimal("2") / Decimal("3")
        expected_accrued = Decimal("4") / Decimal("3")
        r = Decimal("0.03")
        expected_dirty = sum(
            Decimal("4") * (Decimal("1") + r) ** -(w + k) for k in range(5)
        ) + Decimal("100") * (Decimal("1") + r) ** -(w + 4)
        assert abs(res.accrued_interest - expected_accrued) < Decimal("1e-50")
        assert abs(res.first_period_fraction - w) < Decimal("1e-50")
        assert abs(res.dirty_price - expected_dirty) < Decimal("1e-50")
        assert res.dirty_price == res.clean_price + res.accrued_interest


def test_I05_dirty_equals_clean_plus_accrued_exact():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2022, 2, 28),
        maturity_date=date(2028, 2, 29),
    )
    for settle_dt in (date(2024, 2, 29), date(2024, 5, 17), date(2025, 12, 31)):
        res = price_from_yield(bond, Settlement(settle_dt, market_yield=Decimal("0.081")))
        with localcontext() as ctx:
            ctx.prec = PRECISION
            assert res.dirty_price == res.clean_price + res.accrued_interest


def test_I06_accrued_bounds_and_monotonic_within_period():
    for dc in DayCount:
        bond = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            day_count=dc,
            issue_date=date(2023, 8, 31),
            maturity_date=date(2026, 2, 28),
        )
        one_coupon = Decimal("4")
        # On coupon date -> 0
        assert accrued_interest(bond, Settlement(date(2023, 8, 31))) == Decimal("0")
        assert accrued_interest(bond, Settlement(date(2024, 2, 29))) == Decimal("0")

        # Across leap-year coupon period [2023-08-31, 2024-02-29]
        prev_acc = Decimal("0")
        cur = date(2023, 8, 31)
        while cur < date(2024, 2, 29):
            acc = accrued_interest(bond, Settlement(cur))
            assert Decimal("0") <= acc <= one_coupon
            assert acc >= prev_acc
            prev_acc = acc
            cur += timedelta(days=1)


def test_I06_odd_coupon_accrued_bounds():
    # Short and long odd first coupon accrued bounds
    short_bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 6, 1),
    )
    # First odd coupon is 2.0 (3 months out of 6)
    assert accrued_interest(short_bond, Settlement(date(2024, 3, 1))) == Decimal("0")
    acc_mid = accrued_interest(short_bond, Settlement(date(2024, 4, 15)))
    assert Decimal("0") < acc_mid < Decimal("2.0")

    long_bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2023, 11, 1),
        first_coupon_date=date(2024, 6, 1),
        maturity_date=date(2026, 6, 1),
    )
    assert accrued_interest(long_bond, Settlement(date(2023, 11, 1))) == Decimal("0")
    acc_long = accrued_interest(long_bond, Settlement(date(2024, 3, 1)))
    assert Decimal("0") < acc_long < Decimal("3.5")


def test_I05_I10_odd_last_coupon_pricing_and_duration():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 1, 15),
        last_coupon_date=date(2025, 7, 15),
        maturity_date=date(2026, 4, 15),
    )
    # Settled before last_coupon_date and inside the long odd-last stub
    for settle_dt in (date(2024, 10, 15), date(2025, 10, 15)):
        y = Decimal("0.07")
        res = price_from_yield(bond, Settlement(settle_dt, y))
        with localcontext() as ctx:
            ctx.prec = PRECISION
            assert res.dirty_price == res.clean_price + res.accrued_interest
            h = Decimal("1e-8")
            p_up = dirty_price_from_yield(bond, Settlement(settle_dt, y + h))
            p_dn = dirty_price_from_yield(bond, Settlement(settle_dt, y - h))
            fd_dur = -(p_up - p_dn) / (Decimal("2") * h * res.dirty_price)
            assert abs(res.modified_duration - fd_dur) / res.modified_duration < Decimal("1e-6")
            assert res.convexity > Decimal("0")


def test_I07_price_strictly_decreasing_in_yield():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2022, 6, 30),
        maturity_date=date(2029, 6, 30),
    )
    settle = date(2026, 12, 3)
    yields = [Decimal("-1.5"), Decimal("-0.5"), Decimal("0"), Decimal("0.05"), Decimal("0.08"), Decimal("0.50")]
    dirties = [dirty_price_from_yield(bond, Settlement(settle, y)) for y in yields]
    cleans = [clean_price_from_yield(bond, Settlement(settle, y)) for y in yields]
    assert all(dirties[i] > dirties[i + 1] for i in range(len(dirties) - 1))
    assert all(cleans[i] > cleans[i + 1] for i in range(len(cleans) - 1))


def test_I09_zero_coupon_bond_pricing_duration_convexity():
    # Matches sample B003 structure
    bond = Bond(
        bond_id="B003",
        face=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=1,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 1, 10),
        maturity_date=date(2028, 1, 10),
    )
    res = price_from_yield(bond, Settlement(date(2026, 12, 3), market_yield=Decimal("0.078")))
    assert res.accrued_interest == Decimal("0")
    assert res.dirty_price == res.clean_price
    assert Decimal("0") < res.clean_price < Decimal("100")
    assert res.modified_duration > Decimal("0")
    assert res.convexity > Decimal("0")

    # Zero-coupon bond priced at y=0 -> price == face
    res_zero_y = price_from_yield(bond, Settlement(date(2026, 12, 3), market_yield=Decimal("0")))
    assert res_zero_y.clean_price == Decimal("100")


def test_I10_duration_and_convexity_match_finite_difference():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.085"),
        frequency=4,
        day_count=DayCount.E_30_360,
        issue_date=date(2023, 9, 1),
        maturity_date=date(2027, 9, 1),
    )
    settle_dt = date(2025, 11, 12)
    y = Decimal("0.09")
    res = price_from_yield(bond, Settlement(settle_dt, y))

    h = Decimal("1e-8")
    with localcontext() as ctx:
        ctx.prec = PRECISION
        p_up = dirty_price_from_yield(bond, Settlement(settle_dt, y + h))
        p_dn = dirty_price_from_yield(bond, Settlement(settle_dt, y - h))
        p_mid = res.dirty_price

        fd_mod_dur = -(p_up - p_dn) / (Decimal("2") * h * p_mid)
        fd_convexity = (p_up - Decimal("2") * p_mid + p_dn) / (h * h * p_mid)

        rel_err_dur = abs(res.modified_duration - fd_mod_dur) / abs(res.modified_duration)
        rel_err_conv = abs(res.convexity - fd_convexity) / abs(res.convexity)

        assert rel_err_dur < Decimal("1e-6")
        assert rel_err_conv < Decimal("1e-6")
        assert res.convexity > Decimal("0")
        assert modified_duration(bond, Settlement(settle_dt, y)) == res.modified_duration
        assert convexity(bond, Settlement(settle_dt, y)) == res.convexity


def test_I14_pricing_invalid_inputs_and_rounding():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
    )
    # Missing yield
    with pytest.raises(ValidationError):
        price_from_yield(bond, Settlement(date(2025, 1, 1)))
    # Settlement < issue_date
    with pytest.raises(ValidationError):
        price_from_yield(bond, Settlement(date(2023, 12, 31), Decimal("0.05")))
    with pytest.raises(ValidationError):
        accrued_interest(bond, Settlement(date(2023, 12, 31)))
    # Settlement >= maturity_date
    with pytest.raises(ValidationError):
        price_from_yield(bond, Settlement(date(2026, 1, 1), Decimal("0.05")))
    # yield <= -frequency
    with pytest.raises(ValidationError):
        price_from_yield(bond, Settlement(date(2025, 1, 1)), yield_rate=Decimal("-2"))
    with pytest.raises(ValidationError):
        price_from_yield(bond, Settlement(date(2025, 1, 1)), yield_rate=float("nan"))

    # ROUND_HALF_EVEN output rounding
    assert round_output(Decimal("100.1234565"), 6) == Decimal("100.123456")
    assert round_output(Decimal("100.1234575"), 6) == Decimal("100.123458")


# ---------------------------------------------------------------------------
# Hypothesis property tests (derandomized per AGENTS.md)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=100)
@given(
    issue=st.dates(min_value=date(2005, 1, 1), max_value=date(2025, 12, 31)),
    span_days=st.integers(min_value=40, max_value=3650),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4, 12]),
    conv=st.sampled_from(list(DayCount)),
    rate=st.decimals(min_value=Decimal("0"), max_value=Decimal("0.20"), places=4, allow_nan=False, allow_infinity=False),
    y1=st.decimals(min_value=Decimal("-0.50"), max_value=Decimal("0.30"), places=4, allow_nan=False, allow_infinity=False),
    dy=st.decimals(min_value=Decimal("0.0001"), max_value=Decimal("0.10"), places=4, allow_nan=False, allow_infinity=False),
)
def test_I05_I06_I07_I10_pricing_invariants_property(
    issue: date,
    span_days: int,
    settle_frac: float,
    freq: int,
    conv: DayCount,
    rate: Decimal,
    y1: Decimal,
    dy: Decimal,
):
    maturity = issue + timedelta(days=span_days)
    settle_dt = issue + timedelta(days=int(span_days * settle_frac))
    assume(issue <= settle_dt < maturity)
    assume(day_count_days(settle_dt, maturity, conv) > 0)
    assume(y1 > -Decimal(freq))

    bond = Bond(
        face=Decimal("100"),
        coupon_rate=rate,
        frequency=freq,
        day_count=conv,
        issue_date=issue,
        maturity_date=maturity,
    )
    y2 = y1 + dy
    res1 = price_from_yield(bond, Settlement(settle_dt, y1))
    res2 = price_from_yield(bond, Settlement(settle_dt, y2))

    # I05: exact Decimal equality in reference path
    with localcontext() as ctx:
        ctx.prec = PRECISION
        assert res1.dirty_price == res1.clean_price + res1.accrued_interest

    # I06: accrued bounds
    flows = generate_schedule(bond, Settlement(settle_dt))
    assert Decimal("0") <= res1.accrued_interest <= flows[0].coupon_amount

    # I07: strictly decreasing in yield
    assert res1.dirty_price > res2.dirty_price
    assert res1.clean_price > res2.clean_price

    # I10: convexity > 0 and modified duration matches central finite difference
    assert res1.convexity > Decimal("0")
    assert res1.modified_duration > Decimal("0")

    h = Decimal("1e-7")
    assume(y1 - h > -Decimal(freq))
    with localcontext() as ctx:
        ctx.prec = PRECISION
        p_up = dirty_price_from_yield(bond, Settlement(settle_dt, y1 + h))
        p_dn = dirty_price_from_yield(bond, Settlement(settle_dt, y1 - h))
        fd_dur = -(p_up - p_dn) / (Decimal("2") * h * res1.dirty_price)
        assert abs(res1.modified_duration - fd_dur) / res1.modified_duration < Decimal("1e-6")

    # I11: determinism
    assert res1 == price_from_yield(bond, Settlement(settle_dt, y1))
