"""Log-log quadratic demand estimation, price elasticity, and revenue-maximizing price."""

import csv
from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from bondengine.errors import ValidationError
from bondengine.pricing import round_output
from bondengine.types import Bond


@dataclass(frozen=True)
class DemandCurve:
    """Fitted log-log quadratic demand curve: ln(Q) = c0 + c1*u + c2*u^2, u = ln(P) - mean_ln_p."""

    bond_id: str
    mean_ln_price: float
    c0: float
    c1: float
    c2: float
    rev_max_price: float

    def _validate_price(self, price: float) -> float:
        p = float(price)
        if not math.isfinite(p) or p <= 0.0:
            raise ValidationError(f"price must be finite and > 0, got {price!r}")
        return p

    def predict_quantity(self, price: float) -> float:
        """Return predicted demand quantity at price."""
        u = math.log(self._validate_price(price)) - self.mean_ln_price
        return float(math.exp(self.c0 + self.c1 * u + self.c2 * u * u))

    def elasticity(self, price: float) -> float:
        """Return price elasticity of demand d(ln Q)/d(ln P) at price."""
        u = math.log(self._validate_price(price)) - self.mean_ln_price
        return float(self.c1 + 2.0 * self.c2 * u)

    def revenue(self, price: float) -> float:
        """Return predicted revenue P * Q(P) at price."""
        p = self._validate_price(price)
        return p * self.predict_quantity(p)


def fit_demand_curve(
    prices: Sequence[float] | NDArray[np.float64],
    quantities: Sequence[float] | NDArray[np.float64],
    bond_id: str = "",
) -> DemandCurve:
    """Fit a log-log demand curve to (price, quantity) data and solve |elasticity| == 1."""
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.ndim != 1 or q.ndim != 1 or p.shape[0] != q.shape[0]:
        raise ValidationError("prices and quantities must be 1D sequences of equal length")
    if p.shape[0] < 3:
        raise ValidationError(f"At least 3 demand observations required, got {p.shape[0]}")
    if not (np.all(np.isfinite(p)) and np.all(p > 0.0) and np.all(np.isfinite(q)) and np.all(q > 0.0)):
        raise ValidationError("All demand prices and quantities must be finite and > 0")

    order = np.lexsort((q, p))
    p = p[order]
    q = q[order]
    if np.unique(p).size < 3:
        raise ValidationError("At least 3 distinct prices are required to fit demand curve")

    ln_p = np.log(p)
    ln_q = np.log(q)
    mean_x = float(np.mean(ln_p))
    u = ln_p - mean_x
    design = np.column_stack((np.ones_like(u), u, u * u))
    coeffs, _, rank, _ = np.linalg.lstsq(design, ln_q, rcond=None)
    if rank < 3 or not np.all(np.isfinite(coeffs)):
        raise ValidationError("Demand observations are rank-deficient for log-log fit")

    c0, c1, c2 = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))
    if c2 >= -1e-12:
        raise ValidationError(f"Fitted log-demand must be strictly concave (c2 < 0), got c2={c2}")

    ln_p_star = mean_x + (-1.0 - c1) / (2.0 * c2)
    p_star = float(math.exp(ln_p_star))
    if not math.isfinite(p_star) or p_star <= 0.0:
        raise ValidationError("Revenue-maximizing price is non-finite")

    return DemandCurve(bond_id=bond_id, mean_ln_price=mean_x, c0=c0, c1=c1, c2=c2, rev_max_price=p_star)


def load_demand_csv(path: str) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Load (price, quantity) demand observations grouped by bond_id."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            bid = row["bond_id"].strip()
            grouped.setdefault(bid, []).append((float(row["price"]), float(row["quantity"])))
    return {
        bid: (
            np.array([pt[0] for pt in pts], dtype=np.float64),
            np.array([pt[1] for pt in pts], dtype=np.float64),
        )
        for bid, pts in grouped.items()
    }


def analyze_portfolio_demand(
    bonds: Sequence[Bond],
    clean_prices: NDArray[np.float64],
    demand_by_id: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> list[tuple[str, float, float, float, float]]:
    """Compute (bond_id, clean_price, elasticity, rev_max_price, elasticity_at_opt) per bond."""
    results: list[tuple[str, float, float, float, float]] = []
    for i, bond in enumerate(bonds):
        if bond.bond_id not in demand_by_id:
            continue
        px = float(clean_prices[i])
        prices, quantities = demand_by_id[bond.bond_id]
        curve = fit_demand_curve(prices, quantities, bond_id=bond.bond_id)
        eps = curve.elasticity(px)
        p_star = curve.rev_max_price
        results.append((bond.bond_id, px, eps, p_star, curve.elasticity(p_star)))
    return results


def format_elasticity_table(rows: Sequence[tuple[str, float, float, float, float]]) -> str:
    """Format portfolio elasticity and revenue-maximization results as an aligned table."""
    headers = ("bond_id", "clean_price", "elasticity", "rev_max_price", "elast_at_opt")
    str_rows = [
        (
            bid,
            str(round_output(Decimal(str(px)), 6)),
            str(round_output(Decimal(str(eps)), 6)),
            str(round_output(Decimal(str(p_star)), 6)),
            str(round_output(Decimal(str(eps_opt)), 6)),
        )
        for bid, px, eps, p_star, eps_opt in rows
    ]
    widths = [max(len(h), *(len(r[c]) for r in str_rows)) if str_rows else len(h) for c, h in enumerate(headers)]

    def _fmt(vals: tuple[str, ...]) -> str:
        return "  ".join([vals[0].ljust(widths[0]), *(vals[c].rjust(widths[c]) for c in range(1, len(vals)))])

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([_fmt(headers), sep, *(_fmt(r) for r in str_rows)])

