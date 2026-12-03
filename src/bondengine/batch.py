"""Vectorized NumPy float64 batch pricing engine and CSV portfolio loader."""

import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from bondengine.errors import ConvergenceError, ScheduleError, ValidationError
from bondengine.pricing import round_output
from bondengine.types import Bond, DayCount, Settlement

_CONV_TO_CODE: dict[DayCount, int] = {
    DayCount.US_30_360: 0,
    DayCount.E_30_360: 1,
    DayCount.ACT_360: 2,
    DayCount.ACT_365F: 3,
    DayCount.ACT_ACT_ISDA: 4,
}

_DAYS_IN_MONTH = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)
_CUM_DAYS_NONLEAP = np.array([0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int64)


@dataclass(frozen=True)
class BatchPricingResult:
    """Vectorized float64 valuation and risk outputs for N bonds."""

    dirty_price: NDArray[np.float64]
    clean_price: NDArray[np.float64]
    accrued_interest: NDArray[np.float64]
    macaulay_duration: NDArray[np.float64]
    modified_duration: NDArray[np.float64]
    convexity: NDArray[np.float64]


def _is_leap_vec(y: NDArray[np.int64]) -> NDArray[np.bool_]:
    return (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))


def _month_days_vec(y: NDArray[np.int64], m: NDArray[np.int64]) -> NDArray[np.int64]:
    return _DAYS_IN_MONTH[m] + ((m == 2) & _is_leap_vec(y)).astype(np.int64)


def _is_month_end_vec(
    y: NDArray[np.int64], m: NDArray[np.int64], d: NDArray[np.int64]
) -> NDArray[np.bool_]:
    return d == _month_days_vec(y, m)


def _add_months_vec(
    y: NDArray[np.int64],
    m: NDArray[np.int64],
    d: NDArray[np.int64],
    months: NDArray[np.int64],
    eom: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    total = (y * 12 + (m - 1)) + months
    ny, m_idx = np.divmod(total, 12)
    nm = m_idx + 1
    last_d = _month_days_vec(ny, nm)
    nd = np.where(eom, last_d, np.minimum(d, last_d))
    return ny, nm, nd


def _doy0_vec(
    y: NDArray[np.int64], m: NDArray[np.int64], d: NDArray[np.int64]
) -> NDArray[np.int64]:
    return _CUM_DAYS_NONLEAP[m] + (d - 1) + ((m > 2) & _is_leap_vec(y)).astype(np.int64)


def _ordinal_vec(
    y: NDArray[np.int64], m: NDArray[np.int64], d: NDArray[np.int64]
) -> NDArray[np.int64]:
    # Exact day offset consistent with Gregorian calendar differences.
    ym1 = y - 1
    return (
        y * 365
        + np.floor_divide(ym1, 4)
        - np.floor_divide(ym1, 100)
        + np.floor_divide(ym1, 400)
        + _doy0_vec(y, m, d)
    )


def _year_fraction_vec(
    y1: NDArray[np.int64],
    m1: NDArray[np.int64],
    d1: NDArray[np.int64],
    y2: NDArray[np.int64],
    m2: NDArray[np.int64],
    d2: NDArray[np.int64],
    conv_code: NDArray[np.int64],
) -> NDArray[np.float64]:
    ord1 = _ordinal_vec(y1, m1, d1)
    ord2 = _ordinal_vec(y2, m2, d2)
    act_days = (ord2 - ord1).astype(np.float64)

    # 0: 30/360 US
    d1_feb_eom = (m1 == 2) & (d1 == _month_days_vec(y1, m1))
    d2_feb_eom = (m2 == 2) & (d2 == _month_days_vec(y2, m2))
    us_d1 = np.where(d1_feb_eom, 30, d1)
    us_d2 = np.where(d1_feb_eom & d2_feb_eom, 30, d2)
    us_d2 = np.where((us_d2 == 31) & (us_d1 >= 30), 30, us_d2)
    us_d1 = np.where(us_d1 == 31, 30, us_d1)
    yf_us = (360.0 * (y2 - y1) + 30.0 * (m2 - m1) + (us_d2 - us_d1)) / 360.0

    # 1: 30E/360
    eu_d1 = np.where(d1 == 31, 30, d1)
    eu_d2 = np.where(d2 == 31, 30, d2)
    yf_eu = (360.0 * (y2 - y1) + 30.0 * (m2 - m1) + (eu_d2 - eu_d1)) / 360.0

    # 2: ACT/360, 3: ACT/365F
    yf_a360 = act_days / 360.0
    yf_a365 = act_days / 365.0

    # 4: ACT/ACT ISDA
    l1 = np.where(_is_leap_vec(y1), 366.0, 365.0)
    l2 = np.where(_is_leap_vec(y2), 366.0, 365.0)
    doy1 = _doy0_vec(y1, m1, d1).astype(np.float64)
    doy2 = _doy0_vec(y2, m2, d2).astype(np.float64)
    yf_aa = np.where(
        y1 == y2,
        (doy2 - doy1) / l1,
        ((y2 - y1 - 1.0) + (l1 - doy1) / l1) + doy2 / l2,
    )

    out = np.select(
        [conv_code == 0, conv_code == 1, conv_code == 2, conv_code == 3],
        [yf_us, yf_eu, yf_a360, yf_a365],
        default=yf_aa,
    )
    return np.where(ord1 == ord2, 0.0, out)


def _row_sum(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum rows left-to-right so N=1, N>1, padded, and permuted batches are bit-identical."""
    return np.cumsum(x, axis=1)[:, -1]


def price_batch_matrices(
    cf_amounts: NDArray[np.float64],
    cf_times: NDArray[np.float64],
    cf_mask: NDArray[np.bool_],
    yields: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    accrued: NDArray[np.float64],
) -> BatchPricingResult:
    """Pure NumPy float64 vectorized pricing on padded/masked (N, M) cash-flow matrices."""
    cf_amounts = np.asarray(cf_amounts, dtype=np.float64)
    cf_times = np.asarray(cf_times, dtype=np.float64)
    cf_mask = np.asarray(cf_mask, dtype=np.bool_)
    yields = np.asarray(yields, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    accrued = np.asarray(accrued, dtype=np.float64)

    if cf_amounts.ndim != 2 or cf_times.shape != cf_amounts.shape or cf_mask.shape != cf_amounts.shape:
        raise ValidationError("cf_amounts, cf_times, and cf_mask must share 2D shape (N, M)")

    n_bonds = cf_amounts.shape[0]
    if yields.shape != (n_bonds,) or frequencies.shape != (n_bonds,) or accrued.shape != (n_bonds,):
        raise ValidationError("yields, frequencies, and accrued must have shape (N,)")

    if n_bonds == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty)

    if not (
        np.all(np.isfinite(yields))
        and np.all(np.isfinite(frequencies))
        and np.all(np.isfinite(accrued))
        and np.all(np.isfinite(np.where(cf_mask, cf_amounts, 0.0)))
        and np.all(np.isfinite(np.where(cf_mask, cf_times, 0.0)))
    ):
        raise ValidationError("Non-finite input encountered in batch pricing matrices")

    if not np.all(np.isin(frequencies, (1.0, 2.0, 4.0, 12.0))):
        raise ValidationError("All frequencies must be in {1, 2, 4, 12}")
    if not np.all(yields > -frequencies):
        raise ValidationError("All yields must satisfy yield > -frequency")
    if not np.all(np.any(cf_mask, axis=1)):
        raise ValidationError("Every bond in batch must have at least one active cash flow")

    r = yields / frequencies
    one_plus_r = 1.0 + r
    log_one_plus_r = np.log1p(r)[:, None]

    # Mask before and after discounting so padded zeros never contaminate PV or sums.
    safe_times = np.where(cf_mask, cf_times, 0.0)
    safe_amounts = np.where(cf_mask, cf_amounts, 0.0)
    df = np.exp(-safe_times * log_one_plus_r)
    pv = np.where(cf_mask, safe_amounts * df, 0.0)

    dirty = _row_sum(pv)
    clean = dirty - accrued

    t_pv = safe_times * pv
    sum_t_pv = _row_sum(t_pv)
    sum_tt1_pv = _row_sum(t_pv * (safe_times + 1.0))

    macaulay_dur = (sum_t_pv / frequencies) / dirty
    mod_dur = macaulay_dur / one_plus_r
    convexity = (sum_tt1_pv / (frequencies * frequencies * one_plus_r * one_plus_r)) / dirty

    if not (
        np.all(np.isfinite(dirty))
        and np.all(np.isfinite(clean))
        and np.all(np.isfinite(accrued))
        and np.all(np.isfinite(macaulay_dur))
        and np.all(np.isfinite(mod_dur))
        and np.all(np.isfinite(convexity))
    ):
        raise ValidationError("Non-finite output computed in batch pricing")

    return BatchPricingResult(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        macaulay_duration=macaulay_dur,
        modified_duration=mod_dur,
        convexity=convexity,
    )


def _odd_first_weights_vec(
    active: NDArray[np.bool_],
    py1: NDArray[np.int64],
    pm1: NDArray[np.int64],
    pd1: NDArray[np.int64],
    py2: NDArray[np.int64],
    pm2: NDArray[np.int64],
    pd2: NDArray[np.int64],
    sy: NDArray[np.int64],
    sm: NDArray[np.int64],
    sd: NDArray[np.int64],
    step: NDArray[np.int64],
    eom: NDArray[np.bool_],
    conv_code: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized backward quasi-coupon walk for odd first/single periods."""
    n = py1.shape[0]
    total_w = np.zeros(n, dtype=np.float64)
    accrued_w = np.zeros(n, dtype=np.float64)

    if not np.any(active):
        return accrued_w, total_w

    p1_ord = _ordinal_vec(py1, pm1, pd1)
    s_ord = _ordinal_vec(sy, sm, sd)

    q_end_y, q_end_m, q_end_d = py2.copy(), pm2.copy(), pd2.copy()
    running = active.copy()
    j = 1
    while np.any(running):
        qs_y, qs_m, qs_d = _add_months_vec(py2, pm2, pd2, -j * step, eom)
        qs_ord = _ordinal_vec(qs_y, qs_m, qs_d)

        use_p1 = p1_ord >= qs_ord
        seg_y = np.where(use_p1, py1, qs_y)
        seg_m = np.where(use_p1, pm1, qs_m)
        seg_d = np.where(use_p1, pd1, qs_d)
        seg_ord = np.where(use_p1, p1_ord, qs_ord)

        den = _year_fraction_vec(qs_y, qs_m, qs_d, q_end_y, q_end_m, q_end_d, conv_code)
        seg_yf = _year_fraction_vec(seg_y, seg_m, seg_d, q_end_y, q_end_m, q_end_d, conv_code)
        seg_w = np.where(seg_ord == qs_ord, 1.0, np.where(den > 0.0, seg_yf / den, 0.0))
        total_w = np.where(running, total_w + seg_w, total_w)

        q_end_ord = _ordinal_vec(q_end_y, q_end_m, q_end_d)
        has_acc = running & (s_ord > seg_ord)
        if np.any(has_acc):
            use_settle = s_ord <= q_end_ord
            acc_y = np.where(use_settle, sy, q_end_y)
            acc_m = np.where(use_settle, sm, q_end_m)
            acc_d = np.where(use_settle, sd, q_end_d)
            acc_ord = np.where(use_settle, s_ord, q_end_ord)
            acc_yf = _year_fraction_vec(seg_y, seg_m, seg_d, acc_y, acc_m, acc_d, conv_code)
            acc_w = np.where(
                (acc_ord == q_end_ord) & (seg_ord == qs_ord),
                1.0,
                np.where(den > 0.0, acc_yf / den, 0.0),
            )
            accrued_w = np.where(has_acc, accrued_w + acc_w, accrued_w)

        running = running & (qs_ord > p1_ord)
        q_end_y, q_end_m, q_end_d = qs_y, qs_m, qs_d
        j += 1

    return accrued_w, total_w


def _odd_last_weights_vec(
    active: NDArray[np.bool_],
    py1: NDArray[np.int64],
    pm1: NDArray[np.int64],
    pd1: NDArray[np.int64],
    py2: NDArray[np.int64],
    pm2: NDArray[np.int64],
    pd2: NDArray[np.int64],
    sy: NDArray[np.int64],
    sm: NDArray[np.int64],
    sd: NDArray[np.int64],
    step: NDArray[np.int64],
    eom: NDArray[np.bool_],
    conv_code: NDArray[np.int64],
    need_accrued: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized forward quasi-coupon walk for odd last periods."""
    n = py1.shape[0]
    total_w = np.zeros(n, dtype=np.float64)
    accrued_w = np.zeros(n, dtype=np.float64)

    if not np.any(active):
        return accrued_w, total_w

    p2_ord = _ordinal_vec(py2, pm2, pd2)
    s_ord = _ordinal_vec(sy, sm, sd)

    qs_y, qs_m, qs_d = py1.copy(), pm1.copy(), pd1.copy()
    running = active.copy()
    j = 1
    while np.any(running):
        qe_y, qe_m, qe_d = _add_months_vec(py1, pm1, pd1, j * step, eom)
        qe_ord = _ordinal_vec(qe_y, qe_m, qe_d)
        qs_ord = _ordinal_vec(qs_y, qs_m, qs_d)

        use_p2 = p2_ord <= qe_ord
        seg_y = np.where(use_p2, py2, qe_y)
        seg_m = np.where(use_p2, pm2, qe_m)
        seg_d = np.where(use_p2, pd2, qe_d)
        seg_ord = np.where(use_p2, p2_ord, qe_ord)

        den = _year_fraction_vec(qs_y, qs_m, qs_d, qe_y, qe_m, qe_d, conv_code)
        seg_yf = _year_fraction_vec(qs_y, qs_m, qs_d, seg_y, seg_m, seg_d, conv_code)
        seg_w = np.where(seg_ord == qe_ord, 1.0, np.where(den > 0.0, seg_yf / den, 0.0))
        total_w = np.where(running, total_w + seg_w, total_w)

        has_acc = running & need_accrued & (s_ord > qs_ord)
        if np.any(has_acc):
            use_settle = s_ord <= seg_ord
            acc_y = np.where(use_settle, sy, seg_y)
            acc_m = np.where(use_settle, sm, seg_m)
            acc_d = np.where(use_settle, sd, seg_d)
            acc_ord = np.where(use_settle, s_ord, seg_ord)
            acc_yf = _year_fraction_vec(qs_y, qs_m, qs_d, acc_y, acc_m, acc_d, conv_code)
            acc_w = np.where(
                acc_ord == qe_ord,
                1.0,
                np.where(den > 0.0, acc_yf / den, 0.0),
            )
            accrued_w = np.where(has_acc, accrued_w + acc_w, accrued_w)

        running = running & (qe_ord < p2_ord)
        qs_y, qs_m, qs_d = qe_y, qe_m, qe_d
        j += 1

    return accrued_w, total_w


def _prepare_cashflow_matrices(
    face: NDArray[np.float64],
    coupon_rate: NDArray[np.float64],
    frequency: NDArray[np.int64],
    conv_code: NDArray[np.int64],
    iy: NDArray[np.int64],
    im: NDArray[np.int64],
    id_: NDArray[np.int64],
    my: NDArray[np.int64],
    mm: NDArray[np.int64],
    md: NDArray[np.int64],
    sy: NDArray[np.int64],
    sm: NDArray[np.int64],
    sd: NDArray[np.int64],
    has_first: NDArray[np.bool_] | None = None,
    fy: NDArray[np.int64] | None = None,
    fm: NDArray[np.int64] | None = None,
    fd: NDArray[np.int64] | None = None,
    has_last: NDArray[np.bool_] | None = None,
    ly: NDArray[np.int64] | None = None,
    lm: NDArray[np.int64] | None = None,
    ld: NDArray[np.int64] | None = None,
    eom_override: NDArray[np.int8] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """Build padded/masked (N, M) cash-flow matrices, frequencies, and accrued interest."""
    n = face.shape[0]
    if has_first is None:
        has_first = np.zeros(n, dtype=np.bool_)
        fy = np.zeros(n, dtype=np.int64)
        fm = np.ones(n, dtype=np.int64)
        fd = np.ones(n, dtype=np.int64)
    if has_last is None:
        has_last = np.zeros(n, dtype=np.bool_)
        ly = np.zeros(n, dtype=np.int64)
        lm = np.ones(n, dtype=np.int64)
        ld = np.ones(n, dtype=np.int64)
    if eom_override is None:
        eom_override = np.full(n, -1, dtype=np.int8)

    assert fy is not None and fm is not None and fd is not None
    assert ly is not None and lm is not None and ld is not None

    if not (np.all(np.isfinite(face)) and np.all(face > 0.0)):
        raise ValidationError("All face values must be finite and > 0")
    if not (np.all(np.isfinite(coupon_rate)) and np.all(coupon_rate >= 0.0)):
        raise ValidationError("All coupon_rate values must be finite and >= 0")
    if not np.all(np.isin(frequency, (1, 2, 4, 12))):
        raise ValidationError("All frequencies must be in {1, 2, 4, 12}")

    issue_ord = _ordinal_vec(iy, im, id_)
    mat_ord = _ordinal_vec(my, mm, md)
    settle_ord = _ordinal_vec(sy, sm, sd)
    first_ord = np.where(has_first, _ordinal_vec(fy, fm, fd), 0)
    last_ord = np.where(has_last, _ordinal_vec(ly, lm, ld), 0)

    if not np.all((issue_ord <= settle_ord) & (settle_ord < mat_ord)):
        raise ValidationError("All bonds must satisfy issue_date <= settlement_date < maturity_date")

    ay = np.where(has_last, ly, my)
    am = np.where(has_last, lm, mm)
    ad = np.where(has_last, ld, md)
    anchor_is_eom = _is_month_end_vec(ay, am, ad)
    eom = np.where(eom_override < 0, anchor_is_eom, eom_override == 1)
    step = 12 // frequency

    # O(1) alignment check for explicit first_coupon_date != maturity_date.
    check_first = has_first & (~(~has_last & (first_ord == mat_ord)))
    if np.any(check_first):
        diff_m = (ay * 12 + (am - 1)) - (fy * 12 + (fm - 1))
        q, rem = np.divmod(diff_m, step)
        al_y, al_m, al_d = _add_months_vec(ay, am, ad, -q * step, eom)
        aligned = (q >= 0) & (rem == 0) & (al_y == fy) & (al_m == fm) & (al_d == fd)
        if not np.all(aligned | ~check_first):
            raise ScheduleError("first_coupon_date does not align with regular backward schedule")

    # Backward grid from anchor covering settlement_date (plus 1 prior grid point).
    months_to_settle = np.maximum(0, (ay * 12 + am) - (sy * 12 + sm))
    m_grid = max(2, int(np.max(months_to_settle // step)) + 4)
    k_idx = np.arange(m_grid, dtype=np.int64)[None, :]
    gy, gm, gd = _add_months_vec(
        ay[:, None], am[:, None], ad[:, None], -k_idx * step[:, None], eom[:, None]
    )
    g_ord = _ordinal_vec(gy, gm, gd)

    reg_active = (g_ord > settle_ord[:, None]) & np.where(
        has_first[:, None], g_ord >= first_ord[:, None], g_ord > issue_ord[:, None]
    )
    n_reg = np.sum(reg_active, axis=1)
    row_idx = np.arange(n, dtype=np.int64)

    # First active flow (d_prev, d_next) for accrued interest & fractional period w.
    has_reg = n_reg > 0
    k_first = np.maximum(0, n_reg - 1)
    prev_k = np.minimum(m_grid - 1, n_reg)

    first_next_y = np.where(has_reg, gy[row_idx, k_first], my)
    first_next_m = np.where(has_reg, gm[row_idx, k_first], mm)
    first_next_d = np.where(has_reg, gd[row_idx, k_first], md)
    first_next_ord = np.where(has_reg, g_ord[row_idx, k_first], mat_ord)

    prev_grid_y = gy[row_idx, prev_k]
    prev_grid_m = gm[row_idx, prev_k]
    prev_grid_d = gd[row_idx, prev_k]
    prev_grid_ord = g_ord[row_idx, prev_k]

    in_explicit_first = has_reg & has_first & (first_next_ord == first_ord)
    use_issue_prev = has_reg & (in_explicit_first | (prev_grid_ord < issue_ord))

    d_prev_y = np.where(has_reg, np.where(use_issue_prev, iy, prev_grid_y), ly)
    d_prev_m = np.where(has_reg, np.where(use_issue_prev, im, prev_grid_m), lm)
    d_prev_d = np.where(has_reg, np.where(use_issue_prev, id_, prev_grid_d), ld)
    d_prev_ord = np.where(has_reg, np.where(use_issue_prev, issue_ord, prev_grid_ord), last_ord)

    first_is_odd = np.where(
        has_reg,
        np.where(in_explicit_first, prev_grid_ord != issue_ord, prev_grid_ord < issue_ord),
        np.full(n, False, dtype=np.bool_),
    )
    odd_last_only = (~has_reg) & has_last

    # Regular first period fractions
    reg_first = has_reg & (~first_is_odd)
    denom_reg = np.where(
        reg_first,
        _year_fraction_vec(d_prev_y, d_prev_m, d_prev_d, first_next_y, first_next_m, first_next_d, conv_code),
        1.0,
    )
    num_reg = np.where(
        reg_first & (d_prev_ord != settle_ord),
        _year_fraction_vec(d_prev_y, d_prev_m, d_prev_d, sy, sm, sd, conv_code),
        0.0,
    )
    accrued_w_reg = np.where(reg_first, num_reg / denom_reg, 0.0)
    first_w_reg = np.where(reg_first, 1.0 - accrued_w_reg, 0.0)

    # Odd first / single period fractions
    odd_first_acc_w, odd_first_tot_w = _odd_first_weights_vec(
        first_is_odd,
        d_prev_y,
        d_prev_m,
        d_prev_d,
        first_next_y,
        first_next_m,
        first_next_d,
        sy,
        sm,
        sd,
        step,
        eom,
        conv_code,
    )

    # Odd / explicit last period fractions (when last_coupon_date is specified)
    last_acc_w, last_tot_w = _odd_last_weights_vec(
        has_last,
        ly,
        lm,
        ld,
        my,
        mm,
        md,
        sy,
        sm,
        sd,
        step,
        eom,
        conv_code,
        odd_last_only,
    )

    accrued_w = np.where(
        odd_last_only, last_acc_w, np.where(first_is_odd, odd_first_acc_w, accrued_w_reg)
    )
    first_w = np.where(
        odd_last_only,
        last_tot_w - last_acc_w,
        np.where(first_is_odd, odd_first_tot_w - odd_first_acc_w, first_w_reg),
    )

    # Build padded/masked (N, M_total) matrices in ascending payment-date order
    n_flows = n_reg + has_last.astype(np.int64)
    m_total = int(np.max(n_flows))
    j_idx = np.arange(m_total, dtype=np.int64)[None, :]
    cf_mask = j_idx < n_flows[:, None]

    freq_f = frequency.astype(np.float64)
    reg_coupon = np.where(coupon_rate == 0.0, 0.0, face * coupon_rate / freq_f)

    cf_amounts = np.where(j_idx < n_reg[:, None], reg_coupon[:, None], 0.0)
    cf_amounts[:, 0] = np.where(
        has_reg & first_is_odd, reg_coupon * odd_first_tot_w, cf_amounts[:, 0]
    )

    if np.any(has_last):
        hl_rows = row_idx[has_last]
        hl_cols = n_reg[has_last]
        cf_amounts[hl_rows, hl_cols] = reg_coupon[has_last] * last_tot_w[has_last]

    cf_amounts[row_idx, n_flows - 1] += face
    cf_amounts = np.where(cf_mask, cf_amounts, 0.0)

    cf_times = first_w[:, None] + j_idx.astype(np.float64)
    hl_with_reg = has_last & has_reg
    if np.any(hl_with_reg):
        hlr_rows = row_idx[hl_with_reg]
        hlr_cols = n_reg[hl_with_reg]
        cf_times[hlr_rows, hlr_cols] = (
            first_w[hl_with_reg] + (n_reg[hl_with_reg] - 1).astype(np.float64) + last_tot_w[hl_with_reg]
        )
    cf_times = np.where(cf_mask, cf_times, 0.0)

    accrued = np.where((coupon_rate == 0.0) | (accrued_w == 0.0), 0.0, reg_coupon * accrued_w)
    return cf_amounts, cf_times, cf_mask, freq_f, accrued


def price_batch_arrays(
    face: NDArray[np.float64],
    coupon_rate: NDArray[np.float64],
    frequency: NDArray[np.int64],
    conv_code: NDArray[np.int64],
    iy: NDArray[np.int64],
    im: NDArray[np.int64],
    id_: NDArray[np.int64],
    my: NDArray[np.int64],
    mm: NDArray[np.int64],
    md: NDArray[np.int64],
    sy: NDArray[np.int64],
    sm: NDArray[np.int64],
    sd: NDArray[np.int64],
    yields: NDArray[np.float64],
    has_first: NDArray[np.bool_] | None = None,
    fy: NDArray[np.int64] | None = None,
    fm: NDArray[np.int64] | None = None,
    fd: NDArray[np.int64] | None = None,
    has_last: NDArray[np.bool_] | None = None,
    ly: NDArray[np.int64] | None = None,
    lm: NDArray[np.int64] | None = None,
    ld: NDArray[np.int64] | None = None,
    eom_override: NDArray[np.int8] | None = None,
) -> BatchPricingResult:
    """Vectorized float64 schedule construction and pricing from columnar NumPy arrays."""
    if face.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty)

    yields_arr = np.asarray(yields, dtype=np.float64)
    if not (np.all(np.isfinite(yields_arr)) and np.all(yields_arr > -frequency)):
        raise ValidationError("All yields must be finite and > -frequency")

    cf_amounts, cf_times, cf_mask, freq_f, accrued = _prepare_cashflow_matrices(
        face, coupon_rate, frequency, conv_code,
        iy, im, id_, my, mm, md, sy, sm, sd,
        has_first, fy, fm, fd, has_last, ly, lm, ld, eom_override,
    )
    return price_batch_matrices(cf_amounts, cf_times, cf_mask, yields_arr, freq_f, accrued)


def yield_batch_matrices(
    cf_amounts: NDArray[np.float64],
    cf_times: NDArray[np.float64],
    cf_mask: NDArray[np.bool_],
    target_dirty: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> NDArray[np.float64]:
    """Vectorized float64 safeguarded Newton-bisection yield solver on (N, M) matrices."""
    cf_amounts = np.asarray(cf_amounts, dtype=np.float64)
    cf_times = np.asarray(cf_times, dtype=np.float64)
    cf_mask = np.asarray(cf_mask, dtype=np.bool_)
    target_dirty = np.asarray(target_dirty, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)

    if cf_amounts.ndim != 2 or cf_times.shape != cf_amounts.shape or cf_mask.shape != cf_amounts.shape:
        raise ValidationError("cf_amounts, cf_times, and cf_mask must share 2D shape (N, M)")
    n_bonds = cf_amounts.shape[0]
    if target_dirty.shape != (n_bonds,) or frequencies.shape != (n_bonds,):
        raise ValidationError("target_dirty and frequencies must have shape (N,)")
    if tol <= 0.0 or not np.isfinite(tol):
        raise ValidationError(f"tol must be finite and > 0, got {tol!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValidationError(f"max_iter must be a positive int, got {max_iter!r}")
    if n_bonds == 0:
        return np.empty(0, dtype=np.float64)

    if not (
        np.all(np.isfinite(target_dirty))
        and np.all(target_dirty > 0.0)
        and np.all(np.isfinite(frequencies))
        and np.all(np.isin(frequencies, (1.0, 2.0, 4.0, 12.0)))
        and np.all(np.any(cf_mask, axis=1))
    ):
        raise ValidationError("Invalid target_dirty, frequency, or empty cash-flow mask in yield_batch_matrices")

    safe_amounts = np.where(cf_mask, cf_amounts, 0.0)
    safe_times = np.where(cf_mask, cf_times, 0.0)
    if not np.all(np.max(safe_times, axis=1) > 0.0):
        raise ConvergenceError("Bond has zero remaining day-count duration; yield is undefined")

    def _eval_f_df(y_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        r = y_vec / frequencies
        one_plus_r = 1.0 + r
        pv = np.where(cf_mask, safe_amounts * np.exp(-safe_times * np.log1p(r)[:, None]), 0.0)
        f_val = _row_sum(pv) - target_dirty
        df_val = -_row_sum(safe_times * pv) / (frequencies * one_plus_r)
        return f_val, df_val

    sum_cf = _row_sum(safe_amounts)
    weighted_t = _row_sum(safe_amounts * safe_times) / sum_cf
    y0 = frequencies * ((sum_cf / target_dirty) ** (1.0 / weighted_t) - 1.0)
    y0 = np.maximum(y0, -frequencies * 0.9999)

    f0, _ = _eval_f_df(y0)
    y = y0.copy()
    done = f0 == 0.0

    lo = np.zeros(n_bonds, dtype=np.float64)
    hi = np.zeros(n_bonds, dtype=np.float64)

    need_hi = (~done) & (f0 > 0.0)
    if np.any(need_hi):
        lo = np.where(need_hi, y0, lo)
        step_hi = np.maximum(np.abs(y0), 0.25)
        hi = np.where(need_hi, lo + step_hi, hi)
        for _ in range(128):
            if not np.any(need_hi):
                break
            f_hi, _ = _eval_f_df(np.where(need_hi, hi, 0.0))
            exact = need_hi & (f_hi == 0.0)
            y = np.where(exact, hi, y)
            done = done | exact
            still = need_hi & (f_hi > 0.0)
            lo = np.where(still, hi, lo)
            step_hi = np.where(still, step_hi * 2.0, step_hi)
            hi = np.where(still, lo + step_hi, hi)
            need_hi = still
        if np.any(need_hi):
            raise ConvergenceError("Failed to bracket upper yield bound in yield_batch")

    need_lo = (~done) & (f0 < 0.0)
    if np.any(need_lo):
        hi = np.where(need_lo, y0, hi)
        dist = np.where(need_lo, y0 + frequencies, 1.0)
        for _ in range(128):
            if not np.any(need_lo):
                break
            dist = np.where(need_lo, dist * 0.25, dist)
            cand_lo = -frequencies + dist
            if np.any(need_lo & (cand_lo <= -frequencies)):
                raise ConvergenceError("Target price exceeds representable yield lower bound in yield_batch")
            f_lo, _ = _eval_f_df(np.where(need_lo, cand_lo, 0.0))
            exact = need_lo & (f_lo == 0.0)
            y = np.where(exact, cand_lo, y)
            done = done | exact
            still = need_lo & (f_lo < 0.0)
            hi = np.where(still, cand_lo, hi)
            lo = np.where(need_lo & (~still) & (~exact), cand_lo, lo)
            need_lo = still
        if np.any(need_lo):
            raise ConvergenceError("Failed to bracket lower yield bound in yield_batch")

    y_cur = np.where(done, y, 0.5 * (lo + hi))
    prev_step = hi - lo
    cur_step = prev_step.copy()

    for _ in range(max_iter):
        if np.all(done):
            break
        scale = np.maximum(1.0, np.abs(y_cur))
        done = done | ((~done) & (np.abs(hi - lo) <= tol * scale))
        if np.all(done):
            break

        f_val, df_val = _eval_f_df(np.where(done, 0.0, y_cur))
        done = done | ((~done) & (f_val == 0.0))
        active = ~done
        if not np.any(active):
            break

        lo = np.where(active & (f_val > 0.0), y_cur, lo)
        hi = np.where(active & (f_val < 0.0), y_cur, hi)

        safe_df = np.where(df_val != 0.0, df_val, 1.0)
        y_newt = y_cur - f_val / safe_df
        newton_ok = (
            active
            & (df_val != 0.0)
            & (y_newt > lo)
            & (y_newt < hi)
            & (np.abs(2.0 * f_val) <= np.abs(prev_step * df_val))
        )
        y_next = np.where(newton_ok, y_newt, 0.5 * (lo + hi))
        next_step = np.where(newton_ok, np.abs(y_newt - y_cur), 0.5 * (hi - lo))
        step_conv = newton_ok & (next_step <= tol * np.maximum(1.0, np.abs(y_next)))

        y_cur = np.where(active, y_next, y_cur)
        done = done | step_conv
        prev_step = np.where(active, cur_step, prev_step)
        cur_step = np.where(active, next_step, cur_step)

    if not np.all(done):
        raise ConvergenceError(f"yield_batch did not converge within {max_iter} iterations")
    return y_cur


def _extract_bond_arrays(
    bonds: Sequence[Bond],
    settlements: Sequence[Settlement],
) -> dict[str, NDArray]:
    n = len(bonds)
    return {
        "face": np.fromiter((float(b.face) for b in bonds), dtype=np.float64, count=n),
        "coupon_rate": np.fromiter((float(b.coupon_rate) for b in bonds), dtype=np.float64, count=n),
        "frequency": np.fromiter((b.frequency for b in bonds), dtype=np.int64, count=n),
        "conv_code": np.fromiter((_CONV_TO_CODE[b.day_count] for b in bonds), dtype=np.int64, count=n),
        "iy": np.fromiter((b.issue_date.year for b in bonds), dtype=np.int64, count=n),
        "im": np.fromiter((b.issue_date.month for b in bonds), dtype=np.int64, count=n),
        "id_": np.fromiter((b.issue_date.day for b in bonds), dtype=np.int64, count=n),
        "my": np.fromiter((b.maturity_date.year for b in bonds), dtype=np.int64, count=n),
        "mm": np.fromiter((b.maturity_date.month for b in bonds), dtype=np.int64, count=n),
        "md": np.fromiter((b.maturity_date.day for b in bonds), dtype=np.int64, count=n),
        "sy": np.fromiter((s.settlement_date.year for s in settlements), dtype=np.int64, count=n),
        "sm": np.fromiter((s.settlement_date.month for s in settlements), dtype=np.int64, count=n),
        "sd": np.fromiter((s.settlement_date.day for s in settlements), dtype=np.int64, count=n),
        "has_first": np.fromiter((b.first_coupon_date is not None for b in bonds), dtype=np.bool_, count=n),
        "fy": np.fromiter((b.first_coupon_date.year if b.first_coupon_date else 0 for b in bonds), dtype=np.int64, count=n),
        "fm": np.fromiter((b.first_coupon_date.month if b.first_coupon_date else 1 for b in bonds), dtype=np.int64, count=n),
        "fd": np.fromiter((b.first_coupon_date.day if b.first_coupon_date else 1 for b in bonds), dtype=np.int64, count=n),
        "has_last": np.fromiter((b.last_coupon_date is not None for b in bonds), dtype=np.bool_, count=n),
        "ly": np.fromiter((b.last_coupon_date.year if b.last_coupon_date else 0 for b in bonds), dtype=np.int64, count=n),
        "lm": np.fromiter((b.last_coupon_date.month if b.last_coupon_date else 1 for b in bonds), dtype=np.int64, count=n),
        "ld": np.fromiter((b.last_coupon_date.day if b.last_coupon_date else 1 for b in bonds), dtype=np.int64, count=n),
        "eom_override": np.fromiter(
            (-1 if b.end_of_month is None else (1 if b.end_of_month else 0) for b in bonds),
            dtype=np.int8,
            count=n,
        ),
    }


def price_batch(
    bonds: Sequence[Bond],
    settlements: Sequence[Settlement],
    yields: Sequence[float | Decimal] | NDArray[np.float64] | None = None,
) -> BatchPricingResult:
    """Vectorized float64 pricing for sequences of Bond and Settlement objects."""
    n = len(bonds)
    if n != len(settlements):
        raise ValidationError(f"bonds ({n}) and settlements ({len(settlements)}) lengths must match")
    if yields is not None and len(yields) != n:
        raise ValidationError(f"yields ({len(yields)}) and bonds ({n}) lengths must match")
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty)

    if yields is None:
        if any(s.market_yield is None for s in settlements):
            raise ValidationError("Every Settlement must have market_yield when yields is omitted")
        yield_arr = np.fromiter((float(s.market_yield) for s in settlements), dtype=np.float64, count=n)  # type: ignore[arg-type]
    else:
        yield_arr = np.asarray(yields, dtype=np.float64)

    arr = _extract_bond_arrays(bonds, settlements)
    return price_batch_arrays(**arr, yields=yield_arr)


def yield_batch(
    bonds: Sequence[Bond],
    settlements: Sequence[Settlement],
    prices: Sequence[float | Decimal] | NDArray[np.float64] | None = None,
    *,
    price_is_dirty: bool = False,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> NDArray[np.float64]:
    """Vectorized float64 yield-from-price solver for Bond and Settlement sequences."""
    n = len(bonds)
    if n != len(settlements):
        raise ValidationError(f"bonds ({n}) and settlements ({len(settlements)}) lengths must match")
    if prices is not None and len(prices) != n:
        raise ValidationError(f"prices ({len(prices)}) and bonds ({n}) lengths must match")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if prices is None:
        if price_is_dirty or any(s.clean_price is None for s in settlements):
            raise ValidationError("prices must be provided when Settlement.clean_price is missing")
        px_arr = np.fromiter((float(s.clean_price) for s in settlements), dtype=np.float64, count=n)  # type: ignore[arg-type]
    else:
        px_arr = np.asarray(prices, dtype=np.float64)

    if not (np.all(np.isfinite(px_arr)) and np.all(px_arr > 0.0)):
        raise ValidationError("All prices must be finite and > 0")

    arr = _extract_bond_arrays(bonds, settlements)
    cf_amounts, cf_times, cf_mask, freq_f, accrued = _prepare_cashflow_matrices(**arr)
    target_dirty = px_arr if price_is_dirty else (px_arr + accrued)
    return yield_batch_matrices(
        cf_amounts, cf_times, cf_mask, target_dirty, freq_f, tol=tol, max_iter=max_iter
    )


def resolve_portfolio_yields(
    bonds: Sequence[Bond],
    settlements: Sequence[Settlement],
) -> list[Settlement]:
    """Ensure every Settlement has market_yield, solving from clean_price where omitted."""
    missing_idx = [i for i, s in enumerate(settlements) if s.market_yield is None]
    if not missing_idx:
        return list(settlements)
    for i in missing_idx:
        if settlements[i].clean_price is None:
            bid = bonds[i].bond_id or f"row {i + 1}"
            raise ValidationError(f"{bid}: either market_yield or clean_price must be provided")

    solved = yield_batch(
        [bonds[i] for i in missing_idx],
        [settlements[i] for i in missing_idx],
    )
    resolved = list(settlements)
    for pos, idx in enumerate(missing_idx):
        resolved[idx] = Settlement(
            settlement_date=settlements[idx].settlement_date,
            market_yield=Decimal(str(solved[pos])),
            clean_price=settlements[idx].clean_price,
        )
    return resolved


def load_portfolio_csv(path: str) -> tuple[list[Bond], list[Settlement]]:
    """Load bonds and settlements from a CSV file matching data/sample/bonds.csv schema."""
    bonds: list[Bond] = []
    settlements: list[Settlement] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            first_raw = (row.get("first_coupon_date") or "").strip()
            last_raw = (row.get("last_coupon_date") or "").strip()
            eom_raw = (row.get("end_of_month") or "").strip().lower()
            eom: bool | None = None
            if eom_raw in ("true", "1", "yes"):
                eom = True
            elif eom_raw in ("false", "0", "no"):
                eom = False

            bond = Bond(
                bond_id=(row.get("bond_id") or "").strip(),
                face=Decimal(row["face"]),
                coupon_rate=Decimal(row["coupon_rate"]),
                frequency=int(row["frequency"]),
                day_count=row["day_count"],
                issue_date=date.fromisoformat(row["issue_date"].strip()),
                maturity_date=date.fromisoformat(row["maturity_date"].strip()),
                first_coupon_date=date.fromisoformat(first_raw) if first_raw else None,
                last_coupon_date=date.fromisoformat(last_raw) if last_raw else None,
                end_of_month=eom,
            )
            yld_raw = (row.get("market_yield") or "").strip()
            px_raw = (row.get("clean_price") or "").strip()
            settlement = Settlement(
                settlement_date=date.fromisoformat(row["settlement_date"].strip()),
                market_yield=Decimal(yld_raw) if yld_raw else None,
                clean_price=Decimal(px_raw) if px_raw else None,
            )
            bonds.append(bond)
            settlements.append(settlement)
    return bonds, settlements


def format_pricing_table(
    bonds: Sequence[Bond],
    result: BatchPricingResult,
    settlements: Sequence[Settlement] | None = None,
) -> str:
    """Format batch pricing results into an aligned text table (ROUND_HALF_EVEN at output boundary)."""
    include_ytm = settlements is not None
    headers = (
        ("bond_id", "ytm", "clean_price", "dirty_price", "accrued", "mod_duration", "convexity")
        if include_ytm
        else ("bond_id", "clean_price", "dirty_price", "accrued", "mod_duration", "convexity")
    )
    rows: list[tuple[str, ...]] = []
    for i, b in enumerate(bonds):
        bid = b.bond_id or f"B{i + 1:03d}"
        clean = str(round_output(Decimal(str(result.clean_price[i])), 6))
        dirty = str(round_output(Decimal(str(result.dirty_price[i])), 6))
        accrued = str(round_output(Decimal(str(result.accrued_interest[i])), 6))
        dur = str(round_output(Decimal(str(result.modified_duration[i])), 6))
        conv = str(round_output(Decimal(str(result.convexity[i])), 6))
        if include_ytm:
            assert settlements is not None and settlements[i].market_yield is not None
            ytm = str(round_output(settlements[i].market_yield, 6))
            rows.append((bid, ytm, clean, dirty, accrued, dur, conv))
        else:
            rows.append((bid, clean, dirty, accrued, dur, conv))

    widths = [
        max(len(h), *(len(r[col]) for r in rows)) if rows else len(h)
        for col, h in enumerate(headers)
    ]

    def _fmt_row(vals: tuple[str, ...]) -> str:
        parts = [
            vals[0].ljust(widths[0]),
            *(vals[c].rjust(widths[c]) for c in range(1, len(vals))),
        ]
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep, *(_fmt_row(r) for r in rows)]
    return "\n".join(lines)

