"""Yield-from-price solver: safeguarded Newton-Raphson with bracketing fallback."""

from decimal import Decimal, localcontext

from bondengine.errors import ConvergenceError, ValidationError
from bondengine.pricing import (
    PRECISION,
    _cashflow_times,
    _first_period_weights,
    _validate_settlement_for_pricing,
)
from bondengine.schedule import generate_schedule
from bondengine.types import Bond, Settlement, _to_decimal

_DEFAULT_TOL = Decimal("1e-24")
_DEFAULT_MAX_ITER = 200
_MAX_BRACKET_STEPS = 256


def _eval_f_and_df(
    y: Decimal,
    target_dirty: Decimal,
    freq: Decimal,
    amounts: tuple[Decimal, ...],
    times: tuple[Decimal, ...],
    is_odds: tuple[bool, ...],
) -> tuple[Decimal, Decimal]:
    """Evaluate f(y) = dirty_price(y) - target_dirty and df/dy at prec >= 50."""
    one_plus_r = Decimal("1") + (y / freq)
    inv_one_plus_r = Decimal("1") / one_plus_r

    dirty = Decimal("0")
    sum_t_pv = Decimal("0")

    df_prev = one_plus_r ** (-times[0])
    for idx, (amount, t_k, is_odd) in enumerate(zip(amounts, times, is_odds)):
        if idx == 0:
            df_cur = df_prev
        elif not is_odd:
            df_cur = df_prev * inv_one_plus_r
        else:
            df_cur = one_plus_r ** (-t_k)

        df_prev = df_cur
        if amount != 0:
            pv = amount * df_cur
            dirty += pv
            sum_t_pv += t_k * pv

    f_val = dirty - target_dirty
    df_val = -(sum_t_pv / (freq * one_plus_r))
    return f_val, df_val


def yield_from_price(
    bond: Bond,
    settlement: Settlement,
    price: Decimal | int | str | float | None = None,
    *,
    price_is_dirty: bool = False,
    tol: Decimal = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> Decimal:
    """Solve street-convention yield to maturity from clean (or dirty) price."""
    _validate_settlement_for_pricing(bond, settlement)

    raw_price = settlement.clean_price if (price is None and not price_is_dirty) else price
    if raw_price is None:
        raise ValidationError("price must be provided either directly or via Settlement.clean_price")
    px = _to_decimal(raw_price, "price")
    if px <= 0:
        raise ValidationError(f"price must be > 0, got {px}")

    tol_dec = _to_decimal(tol, "tol")
    if tol_dec <= 0:
        raise ValidationError(f"tol must be > 0, got {tol_dec}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValidationError(f"max_iter must be a positive int, got {max_iter!r}")

    flows = generate_schedule(bond, settlement)
    accrued_w, first_w = _first_period_weights(bond, settlement.settlement_date, flows[0])
    times = tuple(_cashflow_times(bond, flows, first_w))
    if times[-1] <= 0:
        raise ConvergenceError("Bond has zero remaining day-count duration; yield is undefined")

    amounts = tuple(cf.total_amount for cf in flows)
    is_odds = tuple(cf.is_odd for cf in flows)

    with localcontext() as ctx:
        ctx.prec = PRECISION
        freq = Decimal(bond.frequency)
        if price_is_dirty:
            target_dirty = px
        else:
            accrued = (
                Decimal("0")
                if (bond.coupon_rate == 0 or accrued_w == 0)
                else (bond.face * bond.coupon_rate / freq) * accrued_w
            )
            target_dirty = px + accrued

        sum_cf = sum(amounts, Decimal("0"))
        if target_dirty == sum_cf:
            return Decimal("0")

        # Initial guess from duration-weighted zero-coupon approximation.
        weighted_t = sum((a * t for a, t in zip(amounts, times)), Decimal("0")) / sum_cf
        y0 = freq * ((sum_cf / target_dirty) ** (Decimal("1") / weighted_t) - Decimal("1"))
        min_safe_y = -freq * Decimal("0.9999")
        if y0 <= -freq:
            y0 = min_safe_y

        f0, _ = _eval_f_and_df(y0, target_dirty, freq, amounts, times, is_odds)
        if f0 == 0:
            return y0

        # Establish strict sign-changing bracket [lo, hi] with f(lo) > 0 > f(hi).
        if f0 > 0:
            lo = y0
            step = max(abs(y0), Decimal("0.25"))
            hi = lo + step
            for _ in range(_MAX_BRACKET_STEPS):
                f_hi, _ = _eval_f_and_df(hi, target_dirty, freq, amounts, times, is_odds)
                if f_hi == 0:
                    return hi
                if f_hi < 0:
                    break
                lo = hi
                step *= Decimal("2")
                hi = lo + step
            else:
                raise ConvergenceError("Failed to bracket upper yield bound")
        else:
            hi = y0
            dist = hi + freq
            for _ in range(_MAX_BRACKET_STEPS):
                dist /= Decimal("4")
                lo = -freq + dist
                if lo <= -freq:
                    raise ConvergenceError("Target price exceeds representable yield lower bound")
                f_lo, _ = _eval_f_and_df(lo, target_dirty, freq, amounts, times, is_odds)
                if f_lo == 0:
                    return lo
                if f_lo > 0:
                    break
                hi = lo
            else:
                raise ConvergenceError("Failed to bracket lower yield bound")

        # Safeguarded Newton-Raphson with bisection fallback (rtsafe).
        y = (lo + hi) / Decimal("2")
        prev_step = hi - lo
        cur_step = prev_step

        for _ in range(max_iter):
            scale = max(Decimal("1"), abs(y))
            if abs(hi - lo) <= tol_dec * scale:
                return y

            f_val, df_val = _eval_f_and_df(y, target_dirty, freq, amounts, times, is_odds)
            if f_val == 0:
                return y

            if f_val > 0:
                lo = y
            else:
                hi = y

            y_newt = y - (f_val / df_val) if df_val != 0 else lo
            newton_ok = (
                df_val != 0
                and lo < y_newt < hi
                and abs(Decimal("2") * f_val) <= abs(prev_step * df_val)
            )
            if newton_ok:
                next_step = abs(y_newt - y)
                y_next = y_newt
            else:
                y_next = (lo + hi) / Decimal("2")
                next_step = (hi - lo) / Decimal("2")

            if newton_ok and next_step <= tol_dec * max(Decimal("1"), abs(y_next)):
                return y_next

            prev_step = cur_step
            cur_step = next_step
            y = y_next

    raise ConvergenceError(f"Yield solver did not converge within {max_iter} iterations")

