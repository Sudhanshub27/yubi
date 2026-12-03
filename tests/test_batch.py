"""Vectorized batch pricing tests (Invariants I11, I12, I13, I14)."""

from datetime import date, timedelta
from decimal import Decimal
import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine.batch import (
    BatchPricingResult,
    load_portfolio_csv,
    price_batch,
    price_batch_matrices,
    yield_batch,
    yield_batch_matrices,
)
from bondengine.daycount import day_count_days
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.pricing import price_from_yield
from bondengine.solver import yield_from_price
from bondengine.types import Bond, DayCount, Settlement


# ---------------------------------------------------------------------------
# Unit & invariant tests (I11, I12, I13, I14)
# ---------------------------------------------------------------------------


def _sample_portfolio() -> tuple[list[Bond], list[Settlement]]:
    bonds, settlements = load_portfolio_csv("data/sample/bonds.csv")
    # Add EOM / Feb 29 / odd-first / odd-last cases to stress batch matrix padding
    extra = [
        (
            Bond(
                bond_id="EOM_FEB29",
                face=Decimal("100"),
                coupon_rate=Decimal("0.0625"),
                frequency=2,
                day_count=DayCount.ACT_ACT_ISDA,
                issue_date=date(2024, 2, 29),
                maturity_date=date(2028, 2, 29),
            ),
            Settlement(date(2025, 11, 18), Decimal("0.058")),
        ),
        (
            Bond(
                bond_id="ODD_FIRST_LONG",
                face=Decimal("100"),
                coupon_rate=Decimal("0.08"),
                frequency=2,
                day_count=DayCount.US_30_360,
                issue_date=date(2023, 11, 1),
                first_coupon_date=date(2024, 6, 1),
                maturity_date=date(2027, 6, 1),
            ),
            Settlement(date(2024, 3, 1), Decimal("0.075")),
        ),
        (
            Bond(
                bond_id="ODD_LAST_SHORT",
                face=Decimal("100"),
                coupon_rate=Decimal("0.07"),
                frequency=4,
                day_count=DayCount.ACT_360,
                issue_date=date(2023, 1, 15),
                last_coupon_date=date(2026, 7, 15),
                maturity_date=date(2026, 9, 15),
            ),
            Settlement(date(2025, 5, 10), Decimal("0.065")),
        ),
    ]
    for b, s in extra:
        bonds.append(b)
        settlements.append(s)
    return bonds, settlements


def test_I11_I13_batch_determinism_scalar_equivalence_and_order_independence():
    bonds, settlements = _sample_portfolio()

    res1 = price_batch(bonds, settlements)
    res2 = price_batch(bonds, settlements)
    assert isinstance(res1, BatchPricingResult)

    # I11: bit-identical repeat runs
    for field in (
        "dirty_price",
        "clean_price",
        "accrued_interest",
        "macaulay_duration",
        "modified_duration",
        "convexity",
    ):
        assert np.array_equal(getattr(res1, field), getattr(res2, field))

    # I13: batch == N scalar calls (bit-identical)
    for i, (b, s) in enumerate(zip(bonds, settlements)):
        single = price_batch([b], [s])
        for field in (
            "dirty_price",
            "clean_price",
            "accrued_interest",
            "macaulay_duration",
            "modified_duration",
            "convexity",
        ):
            assert getattr(res1, field)[i] == getattr(single, field)[0]

    # I13: order independence (permutation invariance, bit-identical)
    perm = [5, 0, 6, 2, 4, 1, 3]
    perm_bonds = [bonds[i] for i in perm]
    perm_settles = [settlements[i] for i in perm]
    res_perm = price_batch(perm_bonds, perm_settles)
    for field in (
        "dirty_price",
        "clean_price",
        "accrued_interest",
        "macaulay_duration",
        "modified_duration",
        "convexity",
    ):
        assert np.array_equal(getattr(res_perm, field), getattr(res1, field)[perm])


def test_I12_batch_vs_decimal_oracle_10000_randomized_bonds():
    # Deterministic seeded RNG per AGENTS.md rule 5
    rng = np.random.default_rng(20261203)
    n_bonds = 10_000

    freqs = np.array([1, 2, 4, 12], dtype=np.int64)
    convs = list(DayCount)
    base_ord = date(2005, 1, 1).toordinal()

    issue_offsets = rng.integers(0, 365 * 20, size=n_bonds)
    span_days = rng.integers(45, 365 * 15, size=n_bonds)
    settle_fracs = rng.uniform(0.0, 0.92, size=n_bonds)
    freq_choices = freqs[rng.integers(0, len(freqs), size=n_bonds)]
    conv_choices = rng.integers(0, len(convs), size=n_bonds)
    # Include ~10% zero-coupon bonds
    is_zero = rng.random(size=n_bonds) < 0.10
    rates = np.where(is_zero, 0.0, np.round(rng.uniform(0.005, 0.16, size=n_bonds), 4))
    yields = np.round(rng.uniform(-0.20, 0.25, size=n_bonds), 4)
    faces = np.where(rng.random(size=n_bonds) < 0.8, 100.0, 1000.0)

    bonds: list[Bond] = []
    settlements: list[Settlement] = []
    for i in range(n_bonds):
        iss = date.fromordinal(int(base_ord + issue_offsets[i]))
        mat = iss + timedelta(days=int(span_days[i]))
        stl = iss + timedelta(days=int(span_days[i] * settle_fracs[i]))
        if stl >= mat:
            stl = mat - timedelta(days=1)
        freq = int(freq_choices[i])
        dc = convs[int(conv_choices[i])]
        if day_count_days(stl, mat, dc) <= 0:
            stl = iss
        yld = Decimal(str(yields[i]))
        if yld <= -freq:
            yld = Decimal(str(-freq + 0.05))
        bonds.append(
            Bond(
                bond_id=f"R{i:05d}",
                face=Decimal(str(faces[i])),
                coupon_rate=Decimal(str(rates[i])),
                frequency=freq,
                day_count=dc,
                issue_date=iss,
                maturity_date=mat,
            )
        )
        settlements.append(Settlement(settlement_date=stl, market_yield=yld))

    batch_res = price_batch(bonds, settlements)

    max_rel_dirty = 0.0
    max_rel_clean = 0.0
    max_rel_dur = 0.0
    max_rel_conv = 0.0
    max_abs_acc = 0.0

    for i in range(n_bonds):
        ref = price_from_yield(bonds[i], settlements[i])
        ref_dirty = float(ref.dirty_price)
        ref_clean = float(ref.clean_price)
        ref_acc = float(ref.accrued_interest)
        ref_dur = float(ref.modified_duration)
        ref_conv = float(ref.convexity)

        rel_dirty = abs(batch_res.dirty_price[i] - ref_dirty) / max(1.0, abs(ref_dirty))
        rel_clean = abs(batch_res.clean_price[i] - ref_clean) / max(1.0, abs(ref_clean))
        rel_dur = abs(batch_res.modified_duration[i] - ref_dur) / max(1e-12, abs(ref_dur))
        rel_conv = abs(batch_res.convexity[i] - ref_conv) / max(1e-12, abs(ref_conv))
        abs_acc = abs(batch_res.accrued_interest[i] - ref_acc)

        if rel_dirty > max_rel_dirty:
            max_rel_dirty = rel_dirty
        if rel_clean > max_rel_clean:
            max_rel_clean = rel_clean
        if rel_dur > max_rel_dur:
            max_rel_dur = rel_dur
        if rel_conv > max_rel_conv:
            max_rel_conv = rel_conv
        if abs_acc > max_abs_acc:
            max_abs_acc = abs_acc

    assert max_rel_dirty <= 1e-9
    assert max_rel_clean <= 1e-9
    assert max_rel_dur <= 1e-9
    assert max_rel_conv <= 1e-9
    assert max_abs_acc <= 1e-9


def test_I14_batch_empty_and_validation_errors():
    empty = price_batch([], [])
    assert empty.dirty_price.shape == (0,)
    assert empty.dirty_price.dtype == np.float64

    bonds, settlements = load_portfolio_csv("data/sample/bonds.csv")
    with pytest.raises(ValidationError):
        price_batch(bonds, settlements[:-1])

    # Yield <= -frequency raises ValidationError
    bad_settle = [Settlement(settlements[0].settlement_date, Decimal("-2"))] + settlements[1:]
    with pytest.raises(ValidationError):
        price_batch(bonds, bad_settle)

    # Matrix kernel NaN / empty mask validation
    with pytest.raises(ValidationError):
        price_batch_matrices(
            cf_amounts=np.array([[100.0]]),
            cf_times=np.array([[1.0]]),
            cf_mask=np.array([[True]]),
            yields=np.array([np.nan]),
            frequencies=np.array([2.0]),
            accrued=np.array([0.0]),
        )
    with pytest.raises(ValidationError):
        price_batch_matrices(
            cf_amounts=np.array([[100.0]]),
            cf_times=np.array([[1.0]]),
            cf_mask=np.array([[False]]),
            yields=np.array([0.05]),
            frequencies=np.array([2.0]),
            accrued=np.array([0.0]),
        )


# ---------------------------------------------------------------------------
# Hypothesis property test (I11, I12, I13)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=100, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=12),
    data=st.data(),
)
def test_I11_I12_I13_batch_property(n: int, data: st.DataObject):
    bonds: list[Bond] = []
    settlements: list[Settlement] = []
    for i in range(n):
        iss = data.draw(st.dates(min_value=date(2010, 1, 1), max_value=date(2025, 12, 31)))
        span = data.draw(st.integers(min_value=45, max_value=3650))
        mat = iss + timedelta(days=span)
        s_frac = data.draw(st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False))
        stl = iss + timedelta(days=int(span * s_frac))
        assume(iss <= stl < mat)
        freq = data.draw(st.sampled_from([1, 2, 4, 12]))
        dc = data.draw(st.sampled_from(list(DayCount)))
        assume(day_count_days(stl, mat, dc) > 0)
        rate = data.draw(st.decimals(min_value=Decimal("0"), max_value=Decimal("0.20"), places=4, allow_nan=False, allow_infinity=False))
        yld = data.draw(st.decimals(min_value=Decimal("-0.50"), max_value=Decimal("0.30"), places=4, allow_nan=False, allow_infinity=False))
        assume(yld > -Decimal(freq))
        bonds.append(
            Bond(
                bond_id=f"P{i}",
                face=Decimal("100"),
                coupon_rate=rate,
                frequency=freq,
                day_count=dc,
                issue_date=iss,
                maturity_date=mat,
            )
        )
        settlements.append(Settlement(stl, yld))

    res = price_batch(bonds, settlements)
    # I12 parity against Decimal oracle
    for i, (b, s) in enumerate(zip(bonds, settlements)):
        ref = price_from_yield(b, s)
        assert abs(res.clean_price[i] - float(ref.clean_price)) / max(1.0, abs(float(ref.clean_price))) <= 1e-9
        assert abs(res.dirty_price[i] - float(ref.dirty_price)) / max(1.0, abs(float(ref.dirty_price))) <= 1e-9

    # I13 scalar parity
    for i, (b, s) in enumerate(zip(bonds, settlements)):
        s_res = price_batch([b], [s])
        assert res.dirty_price[i] == s_res.dirty_price[0]
        assert res.clean_price[i] == s_res.clean_price[0]


def test_I08_I11_I13_yield_batch_round_trip_and_invariance():
    bonds, settlements = _sample_portfolio()
    priced = price_batch(bonds, settlements)

    # Round-trip from batch clean prices (tol 1e-8 per INVARIANTS I08 fast path)
    y_solved_1 = yield_batch(bonds, settlements, priced.clean_price)
    y_solved_2 = yield_batch(bonds, settlements, priced.clean_price)
    y_true = np.array([float(s.market_yield) for s in settlements], dtype=np.float64)

    assert np.all(np.abs(y_solved_1 - y_true) <= 1e-8)
    # I11 bit-identical repeat runs
    assert np.array_equal(y_solved_1, y_solved_2)

    # I13 scalar equivalence & order independence (bit-identical)
    for i, (b, s) in enumerate(zip(bonds, settlements)):
        y_single = yield_batch([b], [Settlement(s.settlement_date, clean_price=Decimal(str(priced.clean_price[i])))])
        assert y_solved_1[i] == y_single[0]

    perm = [5, 0, 6, 2, 4, 1, 3]
    y_perm = yield_batch([bonds[i] for i in perm], [settlements[i] for i in perm], priced.clean_price[perm])
    assert np.array_equal(y_perm, y_solved_1[perm])

    # Price-is-dirty mode
    y_dirty = yield_batch(bonds, settlements, priced.dirty_price, price_is_dirty=True)
    assert np.all(np.abs(y_dirty - y_true) <= 1e-8)


def test_I08_I12_yield_batch_vs_decimal_oracle_1000_bonds():
    rng = np.random.default_rng(20261204)
    n_bonds = 1_000
    freqs = np.array([1, 2, 4, 12], dtype=np.int64)
    convs = list(DayCount)
    base_ord = date(2008, 1, 1).toordinal()

    bonds: list[Bond] = []
    settlements: list[Settlement] = []
    for i in range(n_bonds):
        iss = date.fromordinal(int(base_ord + rng.integers(0, 365 * 15)))
        span = int(rng.integers(45, 365 * 12))
        mat = iss + timedelta(days=span)
        stl = iss + timedelta(days=int(span * rng.uniform(0.0, 0.90)))
        if stl >= mat:
            stl = mat - timedelta(days=1)
        freq = int(freqs[int(rng.integers(0, len(freqs)))])
        dc = convs[int(rng.integers(0, len(convs)))]
        if day_count_days(stl, mat, dc) <= 0:
            stl = iss
        rate = Decimal("0") if rng.random() < 0.1 else Decimal(str(round(float(rng.uniform(0.01, 0.15)), 4)))
        yld = Decimal(str(round(float(rng.uniform(-0.30, 0.40)), 4)))
        if yld <= -freq:
            yld = Decimal(str(-freq + 0.05))
        bonds.append(
            Bond(
                bond_id=f"YB{i:04d}",
                face=Decimal("100"),
                coupon_rate=rate,
                frequency=freq,
                day_count=dc,
                issue_date=iss,
                maturity_date=mat,
            )
        )
        settlements.append(Settlement(stl, yld))

    priced = price_batch(bonds, settlements)
    y_batch = yield_batch(bonds, settlements, priced.clean_price)
    y_true = np.array([float(s.market_yield) for s in settlements], dtype=np.float64)
    assert np.max(np.abs(y_batch - y_true)) <= 1e-8

    # Spot-check parity against Decimal solver on first 50 bonds
    for i in range(50):
        y_ref = float(yield_from_price(bonds[i], settlements[i], Decimal(str(priced.clean_price[i]))))
        assert abs(y_batch[i] - y_ref) <= 1e-8


def test_I14_I15_yield_batch_errors():
    empty = yield_batch([], [], np.empty(0, dtype=np.float64))
    assert empty.shape == (0,)

    bonds, settlements = load_portfolio_csv("data/sample/bonds.csv")
    with pytest.raises(ValidationError):
        yield_batch(bonds, settlements, np.array([98.0, 0.0, 92.0, 99.0]))
    with pytest.raises(ValidationError):
        yield_batch(bonds, settlements, np.array([98.0, np.nan, 92.0, 99.0]))
    with pytest.raises(ConvergenceError):
        yield_batch_matrices(
            cf_amounts=np.array([[100.0]]),
            cf_times=np.array([[1.0]]),
            cf_mask=np.array([[True]]),
            target_dirty=np.array([90.0]),
            frequencies=np.array([2.0]),
            max_iter=1,
        )

