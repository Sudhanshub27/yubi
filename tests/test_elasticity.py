"""Price elasticity of demand tests (Invariants I11, I14, I16)."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from bondengine.batch import load_portfolio_csv, price_batch
from bondengine.elasticity import (
    DemandCurve,
    analyze_portfolio_demand,
    fit_demand_curve,
    load_demand_csv,
)
from bondengine.errors import ValidationError


# ---------------------------------------------------------------------------
# Unit & invariant tests (I16, I11, I14)
# ---------------------------------------------------------------------------


def test_I16_exact_recovery_and_scaling_laws():
    # Exact noiseless quadratic log-log demand: ln(Q) = 8 - 0.5 ln(P) - 0.8 (ln(P) - ln(100))^2
    prices = np.linspace(80.0, 120.0, 15)
    u = np.log(prices / 100.0)
    quantities = np.exp(7.0 - 1.2 * u - 2.5 * u * u)

    curve = fit_demand_curve(prices, quantities, bond_id="SYNTH")
    assert isinstance(curve, DemandCurve)

    # Elasticity at P=100 is exactly -1.2 (negative for normal demand)
    eps_100 = curve.elasticity(100.0)
    assert eps_100 < 0.0
    assert abs(eps_100 - (-1.2)) < 1e-12

    # Revenue-maximizing price occurs where |elasticity| == 1 (tol 1e-12)
    p_star = curve.rev_max_price
    assert abs(abs(curve.elasticity(p_star)) - 1.0) < 1e-12

    # Revenue at p_star is strictly greater than surrounding prices
    rev_star = curve.revenue(p_star)
    for delta in (-10.0, -1.0, -0.01, 0.01, 1.0, 10.0):
        assert rev_star > curve.revenue(p_star + delta)

    # Scaling invariance (proves no hardcoded constants/lookups):
    # - Scaling prices by 2.0 doubles rev_max_price and shifts elasticity evaluation point
    curve_2p = fit_demand_curve(prices * 2.0, quantities)
    assert abs(curve_2p.rev_max_price - 2.0 * p_star) < 1e-11
    assert abs(curve_2p.elasticity(200.0) - eps_100) < 1e-12

    # - Scaling quantities by 5.0 preserves elasticity and rev_max_price
    curve_5q = fit_demand_curve(prices, quantities * 5.0)
    assert abs(curve_5q.rev_max_price - p_star) < 1e-11
    assert abs(curve_5q.elasticity(100.0) - eps_100) < 1e-12


def test_I16_sample_demand_csv_and_portfolio_integration():
    bonds, settlements = load_portfolio_csv("data/sample/bonds.csv")
    pricing = price_batch(bonds, settlements)
    demand_by_id = load_demand_csv("data/sample/demand.csv")

    results = analyze_portfolio_demand(bonds, pricing.clean_price, demand_by_id)
    assert len(results) == len(bonds)

    for bond_id, clean_px, eps, p_star, eps_at_star in results:
        assert bond_id in demand_by_id
        assert clean_px > 0.0
        # Normal downward-sloping demand => negative elasticity at market clean price
        assert eps < 0.0
        # Revenue-maximizing price has |elasticity| == 1 (tol 1e-12)
        assert p_star > 0.0
        assert abs(abs(eps_at_star) - 1.0) < 1e-12


def test_I16_finite_difference_dlnQ_dlnP_and_revenue_max():
    # Downward-sloping linear demand Q = 1000 - 8 P around P in [40, 90]
    prices = np.linspace(40.0, 90.0, 20)
    quantities = 1000.0 - 8.0 * prices
    curve = fit_demand_curve(prices, quantities)

    p_test = 65.0
    h = 1e-7
    fd_eps = (np.log(curve.predict_quantity(p_test * (1.0 + h))) - np.log(curve.predict_quantity(p_test * (1.0 - h)))) / (
        np.log(1.0 + h) - np.log(1.0 - h)
    )
    assert curve.elasticity(p_test) < 0.0
    assert abs(curve.elasticity(p_test) - fd_eps) < 1e-8

    p_star = curve.rev_max_price
    assert abs(abs(curve.elasticity(p_star)) - 1.0) < 1e-12
    # Central finite difference of revenue at p_star is ~0
    d_rev = (curve.revenue(p_star + 1e-5) - curve.revenue(p_star - 1e-5)) / 2e-5
    assert abs(d_rev) < 1e-6


def test_I11_elasticity_determinism_and_order_independence():
    demand_by_id = load_demand_csv("data/sample/demand.csv")
    prices, quantities = demand_by_id["B001"]
    c1 = fit_demand_curve(prices, quantities, bond_id="B001")
    c2 = fit_demand_curve(prices[::-1], quantities[::-1], bond_id="B001")
    assert abs(c1.rev_max_price - c2.rev_max_price) < 1e-12
    assert abs(c1.elasticity(98.0) - c2.elasticity(98.0)) < 1e-12


def test_I14_elasticity_validation_errors():
    # Too few observations
    with pytest.raises(ValidationError):
        fit_demand_curve([90.0, 100.0], [120.0, 100.0])
    # Mismatched lengths
    with pytest.raises(ValidationError):
        fit_demand_curve([90.0, 100.0, 110.0], [120.0, 100.0])
    # Non-positive or non-finite values
    with pytest.raises(ValidationError):
        fit_demand_curve([0.0, 100.0, 110.0], [120.0, 100.0, 90.0])
    with pytest.raises(ValidationError):
        fit_demand_curve([90.0, 100.0, 110.0], [120.0, -5.0, 90.0])
    with pytest.raises(ValidationError):
        fit_demand_curve([90.0, np.nan, 110.0], [120.0, 100.0, 90.0])
    # Non-distinct prices
    with pytest.raises(ValidationError):
        fit_demand_curve([100.0, 100.0, 100.0], [120.0, 110.0, 100.0])
    # Non-concave log-demand (convex / upward-bending, no finite revenue maximum)
    p = np.linspace(80.0, 120.0, 10)
    q_convex = np.exp(5.0 - 0.5 * np.log(p / 100.0) + 2.0 * (np.log(p / 100.0) ** 2))
    with pytest.raises(ValidationError):
        fit_demand_curve(p, q_convex)

    # Invalid evaluation price
    q_valid = np.exp(5.0 - 1.1 * np.log(p / 100.0) - 2.0 * (np.log(p / 100.0) ** 2))
    curve = fit_demand_curve(p, q_valid)
    with pytest.raises(ValidationError):
        curve.elasticity(0.0)
    with pytest.raises(ValidationError):
        curve.elasticity(-10.0)


# ---------------------------------------------------------------------------
# Hypothesis property test (I16)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=100)
@given(
    center=st.floats(min_value=20.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    base_q=st.floats(min_value=50.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    b1=st.floats(min_value=-3.0, max_value=-0.2, allow_nan=False, allow_infinity=False),
    b2=st.floats(min_value=-5.0, max_value=-0.3, allow_nan=False, allow_infinity=False),
)
def test_I16_elasticity_property(center: float, base_q: float, b1: float, b2: float):
    prices = np.linspace(center * 0.8, center * 1.2, 12)
    u = np.log(prices / center)
    quantities = base_q * np.exp(b1 * u + b2 * u * u)

    curve = fit_demand_curve(prices, quantities)
    p_star = curve.rev_max_price

    assert curve.elasticity(center) < 0.0
    assert abs(abs(curve.elasticity(p_star)) - 1.0) < 1e-10
    assert curve.revenue(p_star) >= curve.revenue(p_star * 0.95)
    assert curve.revenue(p_star) >= curve.revenue(p_star * 1.05)

