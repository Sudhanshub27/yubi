"""Decimal reference pricing engine (prec >= 50): price, accrued, duration, convexity."""

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from bondengine.daycount import year_fraction
from bondengine.errors import ValidationError
from bondengine.schedule import _odd_last_weight, add_months, generate_schedule, is_month_end
from bondengine.types import Bond, CashFlow, Settlement, _to_decimal

# Reference path precision >= 50 per INVARIANTS.md; isolated via localcontext().
PRECISION = 64
_WORK_PRECISION = 56
_EXACT_ADD_PRECISION = 128


@dataclass(frozen=True)
class PricingResult:
    """Reference Decimal valuation and risk metrics for a bond at settlement."""

    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    first_period_fraction: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal


def round_output(value: Decimal, places: int = 6) -> Decimal:
    """Apply the single documented output-boundary rounding rule (ROUND_HALF_EVEN)."""
    if not value.is_finite():
        raise ValidationError(f"Cannot round non-finite Decimal: {value!r}")
    if places < 0:
        raise ValidationError(f"places must be >= 0, got {places}")
    quant = Decimal(10) ** (-places)
    return value.quantize(quant, rounding=ROUND_HALF_EVEN)


def _validate_settlement_for_pricing(bond: Bond, settlement: Settlement) -> None:
    if settlement.settlement_date < bond.issue_date:
        raise ValidationError(
            f"settlement_date ({settlement.settlement_date}) must be >= issue_date ({bond.issue_date})"
        )
    if settlement.settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date ({settlement.settlement_date}) must be < maturity_date ({bond.maturity_date})"
        )


def _first_period_weights(
    bond: Bond,
    settlement_date: date,
    first_cf: CashFlow,
) -> tuple[Decimal, Decimal]:
    """Return (accrued_weight, remaining_periods_w) in regular coupon period units."""
    d_prev = first_cf.accrual_start
    d_next = first_cf.accrual_end
    step = 12 // bond.frequency
    anchor = bond.last_coupon_date if bond.last_coupon_date is not None else bond.maturity_date
    eom = is_month_end(anchor) if bond.end_of_month is None else bond.end_of_month

    with localcontext() as ctx:
        ctx.prec = PRECISION

        if not first_cf.is_odd:
            denom = year_fraction(d_prev, d_next, bond.day_count)
            accrued_w = (
                Decimal("0")
                if settlement_date == d_prev
                else year_fraction(d_prev, settlement_date, bond.day_count) / denom
            )
            remaining_w = Decimal("1") - accrued_w
            return accrued_w, remaining_w

        is_odd_last_only = (
            d_next == bond.maturity_date and bond.last_coupon_date is not None
        )
        if is_odd_last_only:
            q_start = d_prev
            total_w = Decimal("0")
            accrued_w = Decimal("0")
            j = 1
            while True:
                q_end = add_months(d_prev, j * step, eom=eom)
                seg_end = min(d_next, q_end)
                den = year_fraction(q_start, q_end, bond.day_count)
                if seg_end == q_end:
                    total_w += Decimal("1")
                else:
                    total_w += year_fraction(q_start, seg_end, bond.day_count) / den

                if settlement_date > q_start:
                    acc_end = min(settlement_date, seg_end)
                    if acc_end == q_end:
                        accrued_w += Decimal("1")
                    else:
                        accrued_w += year_fraction(q_start, acc_end, bond.day_count) / den

                if q_end >= d_next:
                    break
                q_start = q_end
                j += 1
            return accrued_w, total_w - accrued_w

        # Odd first (or single-period) stub: walk backward from d_next.
        q_end = d_next
        total_w = Decimal("0")
        accrued_w = Decimal("0")
        j = 1
        while True:
            q_start = add_months(d_next, -j * step, eom=eom)
            seg_start = max(d_prev, q_start)
            den = year_fraction(q_start, q_end, bond.day_count)
            if seg_start == q_start:
                total_w += Decimal("1")
            else:
                total_w += year_fraction(seg_start, q_end, bond.day_count) / den

            if settlement_date > seg_start:
                acc_end = min(settlement_date, q_end)
                if acc_end == q_end and seg_start == q_start:
                    accrued_w += Decimal("1")
                else:
                    accrued_w += year_fraction(seg_start, acc_end, bond.day_count) / den

            if q_start <= d_prev:
                break
            q_end = q_start
            j += 1
        return accrued_w, total_w - accrued_w


def _cashflow_times(
    bond: Bond,
    flows: tuple[CashFlow, ...],
    first_w: Decimal,
) -> list[Decimal]:
    """Return time t_k (in regular coupon periods from settlement) for each cash flow."""
    step = 12 // bond.frequency
    anchor = bond.last_coupon_date if bond.last_coupon_date is not None else bond.maturity_date
    eom = is_month_end(anchor) if bond.end_of_month is None else bond.end_of_month

    with localcontext() as ctx:
        ctx.prec = PRECISION
        times: list[Decimal] = [first_w]
        t_cur = first_w
        for cf in flows[1:]:
            if not cf.is_odd:
                t_cur += Decimal("1")
            else:
                dt, _ = _odd_last_weight(
                    cf.accrual_start, cf.accrual_end, step, eom, bond.day_count
                )
                t_cur += dt
            times.append(t_cur)
        return times


def accrued_interest(bond: Bond, settlement: Settlement) -> Decimal:
    """Compute reference Decimal accrued interest at settlement."""
    _validate_settlement_for_pricing(bond, settlement)
    if bond.coupon_rate == 0:
        return Decimal("0")

    flows = generate_schedule(bond, settlement)
    accrued_w, _ = _first_period_weights(bond, settlement.settlement_date, flows[0])
    if accrued_w == 0:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = _WORK_PRECISION
        reg_coupon = bond.face * bond.coupon_rate / Decimal(bond.frequency)
        return reg_coupon * accrued_w


def _resolve_yield(bond: Bond, settlement: Settlement, yield_rate: Decimal | int | str | float | None) -> Decimal:
    raw = settlement.market_yield if yield_rate is None else yield_rate
    if raw is None:
        raise ValidationError("yield_rate must be provided either directly or via Settlement.market_yield")
    y = _to_decimal(raw, "yield")
    if y <= -Decimal(bond.frequency):
        raise ValidationError(f"yield ({y}) must be > -frequency ({-bond.frequency})")
    return y


def price_from_yield(
    bond: Bond,
    settlement: Settlement,
    yield_rate: Decimal | int | str | float | None = None,
) -> PricingResult:
    """Compute street-convention Decimal clean/dirty price, accrued, duration, and convexity."""
    _validate_settlement_for_pricing(bond, settlement)
    y = _resolve_yield(bond, settlement, yield_rate)

    flows = generate_schedule(bond, settlement)
    accrued_w, first_w = _first_period_weights(bond, settlement.settlement_date, flows[0])
    times = _cashflow_times(bond, flows, first_w)

    with localcontext() as ctx:
        ctx.prec = PRECISION
        freq = Decimal(bond.frequency)
        one_plus_r = Decimal("1") + (y / freq)

        raw_dirty = Decimal("0")
        sum_t_pv = Decimal("0")
        sum_tt1_pv = Decimal("0")

        for cf, t_k in zip(flows, times):
            amount = cf.total_amount
            if amount == 0:
                continue
            df = one_plus_r ** (-t_k)
            pv = amount * df
            raw_dirty += pv
            sum_t_pv += t_k * pv
            sum_tt1_pv += t_k * (t_k + Decimal("1")) * pv

        macaulay_dur = (sum_t_pv / freq) / raw_dirty
        mod_dur = macaulay_dur / one_plus_r
        conv = (sum_tt1_pv / (freq * freq * one_plus_r * one_plus_r)) / raw_dirty

    with localcontext() as ctx:
        ctx.prec = _WORK_PRECISION
        accrued = (
            Decimal("0")
            if (bond.coupon_rate == 0 or accrued_w == 0)
            else (bond.face * bond.coupon_rate / Decimal(bond.frequency)) * accrued_w
        )
        # Recompute clean at _WORK_PRECISION and dirty via exact addition so
        # dirty == clean + accrued holds exactly in Decimal(prec >= 64) (I05).
        clean = +raw_dirty if accrued == 0 else (raw_dirty - accrued)

    with localcontext() as ctx:
        ctx.prec = _EXACT_ADD_PRECISION
        dirty = clean + accrued

    return PricingResult(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        first_period_fraction=first_w,
        macaulay_duration=macaulay_dur,
        modified_duration=mod_dur,
        convexity=conv,
    )


def dirty_price_from_yield(
    bond: Bond,
    settlement: Settlement,
    yield_rate: Decimal | int | str | float | None = None,
) -> Decimal:
    """Return reference Decimal dirty price from yield."""
    return price_from_yield(bond, settlement, yield_rate).dirty_price


def clean_price_from_yield(
    bond: Bond,
    settlement: Settlement,
    yield_rate: Decimal | int | str | float | None = None,
) -> Decimal:
    """Return reference Decimal clean price from yield."""
    return price_from_yield(bond, settlement, yield_rate).clean_price


def modified_duration(
    bond: Bond,
    settlement: Settlement,
    yield_rate: Decimal | int | str | float | None = None,
) -> Decimal:
    """Return analytical Modified Duration (years) from yield."""
    return price_from_yield(bond, settlement, yield_rate).modified_duration


def convexity(
    bond: Bond,
    settlement: Settlement,
    yield_rate: Decimal | int | str | float | None = None,
) -> Decimal:
    """Return analytical Convexity (years^2) from yield."""
    return price_from_yield(bond, settlement, yield_rate).convexity
