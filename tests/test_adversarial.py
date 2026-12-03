"""Adversarial & boundary edge-case tests (Invariants I01-I15)."""

from datetime import date, datetime, timedelta
from decimal import Decimal, localcontext
import numpy as np
import pytest

from bondengine.batch import price_batch, price_batch_matrices
from bondengine.daycount import PRECISION, year_fraction
from bondengine.elasticity import fit_demand_curve
from bondengine.errors import (
    ConvergenceError,
    ScheduleError,
    UnknownDayCountError,
    UnsupportedFrequencyError,
    ValidationError,
)
from bondengine.pricing import price_from_yield
from bondengine.schedule import generate_schedule
from bondengine.solver import yield_from_price
from bondengine.types import Bond, DayCount, Settlement


def test_I04_I06_settlement_on_coupon_date_all_conventions():
    for freq in (1, 2, 4, 12):
        for dc in DayCount:
            bond = Bond(
                face=Decimal("100"),
                coupon_rate=Decimal("0.065"),
                frequency=freq,
                day_count=dc,
                issue_date=date(2022, 3, 15),
                maturity_date=date(2028, 3, 15),
            )
            settle = Settlement(date(2025, 3, 15), Decimal("0.065"))
            flows = generate_schedule(bond, settle)
            assert flows[0].accrual_start == date(2025, 3, 15)
            assert all(cf.payment_date > date(2025, 3, 15) for cf in flows)

            res = price_from_yield(bond, settle)
            assert res.accrued_interest == Decimal("0")
            assert res.first_period_fraction == Decimal("1")
            assert res.dirty_price == res.clean_price
            assert abs(res.clean_price - Decimal("100")) < Decimal("1e-10")

            b_res = price_batch([bond], [settle])
            assert abs(b_res.clean_price[0] - float(res.clean_price)) <= 1e-9


def test_I05_I08_I12_one_day_before_maturity():
    for dc in (DayCount.E_30_360, DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        bond = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            day_count=dc,
            issue_date=date(2024, 3, 15),
            maturity_date=date(2026, 3, 15),
        )
        settle_dt = date(2026, 3, 14)  # 1 day before maturity
        y = Decimal("0.075")
        settle = Settlement(settle_dt, y)

        flows = generate_schedule(bond, settle)
        assert len(flows) == 1
        assert flows[0].payment_date == date(2026, 3, 15)

        res = price_from_yield(bond, settle)
        with localcontext() as ctx:
            ctx.prec = PRECISION
            assert res.dirty_price == res.clean_price + res.accrued_interest
        assert Decimal("0") < res.first_period_fraction < Decimal("1")
        assert res.modified_duration > Decimal("0")
        assert res.convexity > Decimal("0")

        y_solved = yield_from_price(bond, Settlement(settle_dt), res.clean_price)
        assert abs(y_solved - y) < Decimal("1e-10")

        b_res = price_batch([bond], [settle])
        assert abs(b_res.clean_price[0] - float(res.clean_price)) / max(1.0, abs(float(res.clean_price))) <= 1e-9
        assert abs(b_res.dirty_price[0] - float(res.dirty_price)) / max(1.0, abs(float(res.dirty_price))) <= 1e-9

    # 30/360 US on 30th -> 31st of same month has 0 30/360 day-count remaining
    bond_3031 = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2025, 7, 31),
        maturity_date=date(2026, 1, 31),
    )
    settle_30 = Settlement(date(2026, 1, 30), Decimal("0.05"))
    res_30 = price_from_yield(bond_3031, settle_30)
    assert np.isfinite(float(res_30.clean_price))
    with pytest.raises(ConvergenceError):
        yield_from_price(bond_3031, Settlement(date(2026, 1, 30)), Decimal("100"))


def test_I07_I08_I12_negative_and_huge_yields():
    for freq, neg_yields in (
        (1, [Decimal("-0.01"), Decimal("-0.50"), Decimal("-0.95")]),
        (2, [Decimal("-0.02"), Decimal("-1.00"), Decimal("-1.95")]),
        (12, [Decimal("-0.05"), Decimal("-5.00"), Decimal("-11.50")]),
    ):
        bond = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=freq,
            day_count=DayCount.ACT_ACT_ISDA,
            issue_date=date(2023, 5, 10),
            maturity_date=date(2028, 5, 10),
        )
        settle_dt = date(2026, 2, 14)

        # Negative yields
        prev_px = None
        for y in neg_yields:
            s = Settlement(settle_dt, y)
            res = price_from_yield(bond, s)
            assert res.dirty_price > Decimal("100")
            assert res.modified_duration > Decimal("0")
            assert res.convexity > Decimal("0")
            if prev_px is not None:
                assert res.dirty_price > prev_px
            prev_px = res.dirty_price

            y_back = yield_from_price(bond, Settlement(settle_dt), res.clean_price)
            assert abs(y_back - y) < Decimal("1e-10")

            b_res = price_batch([bond], [s])
            assert abs(b_res.clean_price[0] - float(res.clean_price)) / abs(float(res.clean_price)) <= 1e-9

    # Huge yields (100%, 500%, 2000%) on semi-annual bond
    bond_huge = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    settle_dt = date(2026, 7, 20)
    for huge_y in (Decimal("1.0"), Decimal("5.0"), Decimal("20.0")):
        s = Settlement(settle_dt, huge_y)
        res = price_from_yield(bond_huge, s)
        assert res.dirty_price > Decimal("0")
        assert res.convexity > Decimal("0")
        y_back = yield_from_price(bond_huge, Settlement(settle_dt), res.dirty_price, price_is_dirty=True)
        assert abs(y_back - huge_y) < Decimal("1e-10")


def test_I01_I03_I08_I12_leap_day_maturity_and_month_end_schedules():
    # Leap-day maturity across all frequencies and ACT/ACT ISDA
    for freq in (1, 2, 4, 12):
        bond = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.065"),
            frequency=freq,
            day_count=DayCount.ACT_ACT_ISDA,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
        )
        settle = Settlement(date(2024, 2, 29), Decimal("0.06"))
        flows = generate_schedule(bond, settle)
        assert flows[-1].payment_date == date(2028, 2, 29)
        if freq == 1:
            assert [cf.payment_date for cf in flows] == [
                date(2025, 2, 28),
                date(2026, 2, 28),
                date(2027, 2, 28),
                date(2028, 2, 29),
            ]
        res = price_from_yield(bond, settle)
        y_back = yield_from_price(bond, Settlement(date(2024, 2, 29)), res.clean_price)
        assert abs(y_back - Decimal("0.06")) < Decimal("1e-10")
        b_res = price_batch([bond], [settle])
        assert abs(b_res.clean_price[0] - float(res.clean_price)) / float(res.clean_price) <= 1e-9

    # Month-end Apr 30 / Jun 30 / Aug 31 / Jan 31 schedules
    for iss, mat, freq in (
        (date(2023, 4, 30), date(2026, 10, 31), 2),
        (date(2024, 1, 31), date(2026, 7, 31), 4),
        (date(2023, 12, 31), date(2025, 2, 28), 12),
    ):
        bond_eom = Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.07"),
            frequency=freq,
            day_count=DayCount.US_30_360,
            issue_date=iss,
            maturity_date=mat,
        )
        settle = Settlement(iss + timedelta(days=45), Decimal("0.072"))
        flows = generate_schedule(bond_eom, settle)
        assert all(
            cf.payment_date.day in (28, 29, 30, 31) for cf in flows
        )
        res = price_from_yield(bond_eom, settle)
        b_res = price_batch([bond_eom], [settle])
        assert abs(b_res.dirty_price[0] - float(res.dirty_price)) / float(res.dirty_price) <= 1e-9


def test_I14_all_invalid_inputs_raise_typed_errors_never_nan():
    # Invalid frequencies
    for bad_freq in (0, -1, 3, 5, 6, 24, True, "2"):
        with pytest.raises(UnsupportedFrequencyError):
            Bond(
                face=Decimal("100"),
                coupon_rate=Decimal("0.05"),
                frequency=bad_freq,  # type: ignore[arg-type]
                day_count=DayCount.ACT_365F,
                issue_date=date(2024, 1, 1),
                maturity_date=date(2026, 1, 1),
            )

    # Unknown day-counts
    for bad_dc in ("ACT/365", "30E/360 ISDA", "BUS/252", "", 99):
        with pytest.raises(UnknownDayCountError):
            Bond(
                face=Decimal("100"),
                coupon_rate=Decimal("0.05"),
                frequency=2,
                day_count=bad_dc,  # type: ignore[arg-type]
                issue_date=date(2024, 1, 1),
                maturity_date=date(2026, 1, 1),
            )

    # Non-finite / out-of-range face & coupon_rate & datetime instead of date
    for bad_face in (Decimal("0"), Decimal("-100"), float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValidationError):
            Bond(
                face=bad_face,  # type: ignore[arg-type]
                coupon_rate=Decimal("0.05"),
                frequency=2,
                day_count=DayCount.ACT_365F,
                issue_date=date(2024, 1, 1),
                maturity_date=date(2026, 1, 1),
            )

    with pytest.raises(ValidationError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("-0.01"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )

    with pytest.raises(ValidationError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=datetime(2024, 1, 1),  # type: ignore[arg-type]
            maturity_date=date(2026, 1, 1),
        )

    # Invalid stub date relations
    with pytest.raises(ScheduleError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 15),
            first_coupon_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
        )
    with pytest.raises(ScheduleError):
        Bond(
            face=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 15),
            first_coupon_date=date(2025, 7, 15),
            last_coupon_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
        )

    # Settlement >= maturity, settlement < issue, yield <= -frequency, price <= 0
    valid_bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
    )
    for bad_settle_dt in (date(2023, 12, 31), date(2026, 1, 1), date(2027, 1, 1)):
        with pytest.raises(ValidationError):
            price_from_yield(valid_bond, Settlement(bad_settle_dt, Decimal("0.05")))
        with pytest.raises(ValidationError):
            yield_from_price(valid_bond, Settlement(bad_settle_dt), Decimal("100"))
        with pytest.raises(ValidationError):
            price_batch([valid_bond], [Settlement(bad_settle_dt, Decimal("0.05"))])

    for bad_yield in (Decimal("-2"), Decimal("-2.0001"), Decimal("-10"), float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            price_from_yield(valid_bond, Settlement(date(2025, 1, 1)), bad_yield)
        with pytest.raises(ValidationError):
            price_batch([valid_bond], [Settlement(date(2025, 1, 1))], [float(bad_yield)])

    for bad_price in (Decimal("0"), Decimal("-1"), float("nan"), float("-inf")):
        with pytest.raises(ValidationError):
            Settlement(date(2025, 1, 1), clean_price=bad_price)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            yield_from_price(valid_bond, Settlement(date(2025, 1, 1)), bad_price)

    # Matrix kernel and day-count and elasticity invalid inputs
    with pytest.raises(ValidationError):
        year_fraction(date(2025, 1, 2), date(2025, 1, 1), DayCount.ACT_365F)
    with pytest.raises(ValidationError):
        price_batch_matrices(
            np.array([[100.0]]),
            np.array([[1.0]]),
            np.array([[True]]),
            np.array([-2.0]),
            np.array([2.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValidationError):
        fit_demand_curve([100.0, 105.0, 110.0], [50.0, np.inf, 40.0])
