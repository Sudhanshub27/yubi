"""Yield solver tests (Invariants I08, I09, I11, I14, I15)."""

import csv
from datetime import date, timedelta
from decimal import Decimal
import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine.daycount import day_count_days
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.pricing import price_from_yield
from bondengine.solver import yield_from_price
from bondengine.types import Bond, DayCount, Settlement


# ---------------------------------------------------------------------------
# Unit & edge-case tests (I08, I14, I15)
# ---------------------------------------------------------------------------


def test_I08_par_and_sample_bonds_round_trip():
    with open("data/sample/bonds.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        bond = Bond(
            bond_id=row["bond_id"],
            face=Decimal(row["face"]),
            coupon_rate=Decimal(row["coupon_rate"]),
            frequency=int(row["frequency"]),
            day_count=row["day_count"],
            issue_date=date.fromisoformat(row["issue_date"]),
            maturity_date=date.fromisoformat(row["maturity_date"]),
        )
        settle_dt = date.fromisoformat(row["settlement_date"])
        y_true = Decimal(row["market_yield"])
        res = price_from_yield(bond, Settlement(settle_dt, y_true))
        y_solved = yield_from_price(bond, Settlement(settle_dt, clean_price=res.clean_price))
        assert abs(y_solved - y_true) < Decimal("1e-10")


def test_I08_par_bond_on_coupon_date_yield_equals_coupon():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.0725"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2022, 6, 15),
        maturity_date=date(2030, 6, 15),
    )
    y = yield_from_price(bond, Settlement(date(2025, 6, 15)), Decimal("100"))
    assert abs(y - Decimal("0.0725")) < Decimal("1e-10")


def test_I08_I09_zero_coupon_and_odd_coupon_round_trip():
    zc = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=1,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 1, 10),
        maturity_date=date(2028, 1, 10),
    )
    for y_true in (Decimal("-0.5"), Decimal("0"), Decimal("0.078"), Decimal("0.85")):
        px = price_from_yield(zc, Settlement(date(2026, 12, 3), y_true)).clean_price
        y_solved = yield_from_price(zc, Settlement(date(2026, 12, 3)), px)
        assert abs(y_solved - y_true) < Decimal("1e-10")

    odd_bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 4, 15),
        first_coupon_date=date(2024, 7, 15),
        last_coupon_date=date(2025, 7, 15),
        maturity_date=date(2025, 10, 15),
    )
    for settle_dt in (date(2024, 5, 1), date(2025, 3, 10), date(2025, 8, 20)):
        y_true = Decimal("0.095")
        res = price_from_yield(odd_bond, Settlement(settle_dt, y_true))
        y_from_clean = yield_from_price(odd_bond, Settlement(settle_dt), res.clean_price)
        y_from_dirty = yield_from_price(
            odd_bond, Settlement(settle_dt), res.dirty_price, price_is_dirty=True
        )
        assert abs(y_from_clean - y_true) < Decimal("1e-10")
        assert abs(y_from_dirty - y_true) < Decimal("1e-10")


def test_I08_I15_distressed_prices_and_extreme_yields():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2020, 1, 15),
        maturity_date=date(2035, 1, 15),
    )
    settle = Settlement(date(2026, 4, 20))

    # Very distressed prices -> high yields, solver must converge and reproduce price
    for distressed_px in (Decimal("10"), Decimal("1"), Decimal("0.05")):
        y = yield_from_price(bond, settle, distressed_px)
        assert y > Decimal("0.20")
        repriced = price_from_yield(bond, settle, y).clean_price
        assert abs(repriced - distressed_px) < Decimal("1e-10")

    # Very high / negative yields approaching -frequency (-2) and very high yields (+5.0)
    for extreme_y in (Decimal("-1.90"), Decimal("-0.50"), Decimal("-0.01"), Decimal("2.00"), Decimal("5.00")):
        px = price_from_yield(bond, settle, extreme_y).clean_price
        y_solved = yield_from_price(bond, settle, px)
        assert abs(y_solved - extreme_y) < Decimal("1e-10")

    # High price above sum of all cash flows -> negative yield
    y_neg = yield_from_price(bond, settle, Decimal("250"))
    assert Decimal("-2") < y_neg < Decimal("0")
    assert abs(price_from_yield(bond, settle, y_neg).clean_price - Decimal("250")) < Decimal("1e-10")


def test_I14_solver_invalid_inputs():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2028, 1, 1),
    )
    # Missing price
    with pytest.raises(ValidationError):
        yield_from_price(bond, Settlement(date(2025, 1, 1)))
    # Non-positive price
    for bad_px in (Decimal("0"), Decimal("-5"), float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            yield_from_price(bond, Settlement(date(2025, 1, 1)), bad_px)
    # Invalid settlement dates
    with pytest.raises(ValidationError):
        yield_from_price(bond, Settlement(date(2023, 12, 31)), Decimal("100"))
    with pytest.raises(ValidationError):
        yield_from_price(bond, Settlement(date(2028, 1, 1)), Decimal("100"))
    # Invalid tol / max_iter
    with pytest.raises(ValidationError):
        yield_from_price(bond, Settlement(date(2025, 1, 1)), Decimal("100"), tol=Decimal("0"))
    with pytest.raises(ValidationError):
        yield_from_price(bond, Settlement(date(2025, 1, 1)), Decimal("100"), max_iter=0)


def test_I15_convergence_error_on_insufficient_iterations_or_zero_duration():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2022, 1, 1),
        maturity_date=date(2032, 1, 1),
    )
    # With max_iter=1 and an off-par price, Newton cannot reach 1e-24 tolerance -> ConvergenceError
    with pytest.raises(ConvergenceError):
        yield_from_price(bond, Settlement(date(2025, 4, 1)), Decimal("73.5"), max_iter=1)

    # Degenerate 1-day 30/360 bond from 30th to 31st has 0 day-count duration -> yield undefined
    degenerate = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count=DayCount.US_30_360,
        issue_date=date(2024, 1, 30),
        maturity_date=date(2024, 1, 31),
    )
    with pytest.raises(ConvergenceError):
        yield_from_price(degenerate, Settlement(date(2024, 1, 30)), Decimal("100"))


def test_I11_solver_determinism():
    bond = Bond(
        face=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2021, 3, 15),
        maturity_date=date(2031, 3, 15),
    )
    s = Settlement(date(2026, 12, 3))
    assert yield_from_price(bond, s, Decimal("96.5")) == yield_from_price(bond, s, Decimal("96.5"))


# ---------------------------------------------------------------------------
# Hypothesis property test: 5,000 bonds round-trip (I08, I15)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=5000, deadline=None)
@given(
    issue=st.dates(min_value=date(2005, 1, 1), max_value=date(2025, 12, 31)),
    span_days=st.integers(min_value=35, max_value=3650),
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([1, 2, 4, 12]),
    conv=st.sampled_from(list(DayCount)),
    rate=st.decimals(min_value=Decimal("0"), max_value=Decimal("0.20"), places=4, allow_nan=False, allow_infinity=False),
    y_true=st.decimals(min_value=Decimal("-0.80"), max_value=Decimal("0.50"), places=4, allow_nan=False, allow_infinity=False),
)
def test_I08_round_trip_5000_bonds_property(
    issue: date,
    span_days: int,
    settle_frac: float,
    freq: int,
    conv: DayCount,
    rate: Decimal,
    y_true: Decimal,
):
    maturity = issue + timedelta(days=span_days)
    settle_dt = issue + timedelta(days=int(span_days * settle_frac))
    assume(issue <= settle_dt < maturity)
    assume(day_count_days(settle_dt, maturity, conv) > 0)
    assume(y_true > -Decimal(freq))

    bond = Bond(
        face=Decimal("100"),
        coupon_rate=rate,
        frequency=freq,
        day_count=conv,
        issue_date=issue,
        maturity_date=maturity,
    )
    settle = Settlement(settle_dt, y_true)
    res = price_from_yield(bond, settle)
    assume(res.clean_price > Decimal("0"))

    y_solved = yield_from_price(bond, Settlement(settle_dt), res.clean_price)
    assert abs(y_solved - y_true) < Decimal("1e-10")

