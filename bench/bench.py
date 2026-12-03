"""Benchmark harness for bondengine: scalar latency, batch throughput, speedup, and parity."""

from datetime import date, timedelta
from decimal import Decimal
import os
from pathlib import Path
import platform
import time

import numpy as np

from bondengine.batch import BatchPricingResult, price_batch, price_batch_arrays
from bondengine.pricing import price_from_yield
from bondengine.solver import yield_from_price
from bondengine.types import Bond, DayCount, Settlement

SEED = 20261203
_DAY_COUNTS = (
    DayCount.US_30_360,
    DayCount.E_30_360,
    DayCount.ACT_360,
    DayCount.ACT_365F,
    DayCount.ACT_ACT_ISDA,
)
_FREQUENCIES = np.array([1, 2, 4, 12], dtype=np.int64)


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _generate_arrays(n: int, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base_ord = date(2005, 1, 1).toordinal()

    issue_ord = base_ord + rng.integers(0, 365 * 20, size=n)
    span_days = rng.integers(60, 365 * 15, size=n)
    mat_ord = issue_ord + span_days
    settle_frac = rng.uniform(0.0, 0.90, size=n)
    settle_ord = np.minimum(mat_ord - 2, issue_ord + (span_days * settle_frac).astype(np.int64))

    freq = _FREQUENCIES[rng.integers(0, len(_FREQUENCIES), size=n)]
    conv_code = rng.integers(0, len(_DAY_COUNTS), size=n)
    is_zero = rng.random(size=n) < 0.10
    coupon_rate = np.where(is_zero, 0.0, np.round(rng.uniform(0.005, 0.16, size=n), 4))
    yields = np.round(rng.uniform(-0.20, 0.25, size=n), 4)
    yields = np.where(yields <= -freq, -freq + 0.05, yields)
    face = np.where(rng.random(size=n) < 0.8, 100.0, 1000.0)

    # Convert ordinals to (year, month, day) arrays via numpy datetime64[D]
    def _ord_to_ymd(ords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        epoch_diff = date(1970, 1, 1).toordinal()
        dt = (ords - epoch_diff).astype("datetime64[D]")
        y_dt = dt.astype("datetime64[Y]")
        m_dt = dt.astype("datetime64[M]")
        y = y_dt.astype(np.int64) + 1970
        m = (m_dt - y_dt.astype("datetime64[M]")).astype(np.int64) + 1
        d = (dt - m_dt.astype("datetime64[D]")).astype(np.int64) + 1
        return y, m, d

    iy, im, id_ = _ord_to_ymd(issue_ord)
    my, mm, md = _ord_to_ymd(mat_ord)
    sy, sm, sd = _ord_to_ymd(settle_ord)

    return {
        "face": face,
        "coupon_rate": coupon_rate,
        "frequency": freq,
        "conv_code": conv_code,
        "iy": iy,
        "im": im,
        "id": id_,
        "my": my,
        "mm": mm,
        "md": md,
        "sy": sy,
        "sm": sm,
        "sd": sd,
        "yields": yields,
    }


def _arrays_to_objects(arr: dict[str, np.ndarray], limit: int | None = None) -> tuple[list[Bond], list[Settlement]]:
    n = len(arr["face"]) if limit is None else limit
    bonds: list[Bond] = []
    settlements: list[Settlement] = []
    for i in range(n):
        bonds.append(
            Bond(
                bond_id=f"B{i:06d}",
                face=Decimal(str(arr["face"][i])),
                coupon_rate=Decimal(str(arr["coupon_rate"][i])),
                frequency=int(arr["frequency"][i]),
                day_count=_DAY_COUNTS[int(arr["conv_code"][i])],
                issue_date=date(int(arr["iy"][i]), int(arr["im"][i]), int(arr["id"][i])),
                maturity_date=date(int(arr["my"][i]), int(arr["mm"][i]), int(arr["md"][i])),
            )
        )
        settlements.append(
            Settlement(
                settlement_date=date(int(arr["sy"][i]), int(arr["sm"][i]), int(arr["sd"][i])),
                market_yield=Decimal(str(arr["yields"][i])),
            )
        )
    return bonds, settlements


def _run_price_arrays(arr: dict[str, np.ndarray]) -> BatchPricingResult:
    return price_batch_arrays(
        face=arr["face"],
        coupon_rate=arr["coupon_rate"],
        frequency=arr["frequency"],
        conv_code=arr["conv_code"],
        iy=arr["iy"],
        im=arr["im"],
        id_=arr["id"],
        my=arr["my"],
        mm=arr["mm"],
        md=arr["md"],
        sy=arr["sy"],
        sm=arr["sm"],
        sd=arr["sd"],
        yields=arr["yields"],
    )


def main() -> None:
    print("=== Bond Engine Benchmark ===")
    print(f"Environment: Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"Platform:    {platform.platform()} ({platform.machine()})")
    print(f"CPU:         {_cpu_model()} ({os.cpu_count()} logical cores)")
    print(
        f"Assumptions: seed={SEED}, maturities=60d..15y, freqs={{1,2,4,12}}, "
        "all 5 day-counts, ~10% zero-coupon, rates=0..16%, yields=-20%..25%, faces={100,1000}"
    )
    print()

    # Warmup
    warm_arr = _generate_arrays(64, seed=SEED)
    warm_b, warm_s = _arrays_to_objects(warm_arr)
    _ = _run_price_arrays(warm_arr)
    _ = price_batch(warm_b, warm_s)
    _ = price_from_yield(warm_b[0], warm_s[0])

    # 1. Scalar Decimal latency percentiles
    n_scalar_price = 1_000
    arr_10k = _generate_arrays(10_000, seed=SEED)
    bonds_1k, settles_1k = _arrays_to_objects(arr_10k, limit=n_scalar_price)

    price_lat_us = np.empty(n_scalar_price, dtype=np.float64)
    t_oracle_start = time.perf_counter()
    for i in range(n_scalar_price):
        t0 = time.perf_counter()
        _ = price_from_yield(bonds_1k[i], settles_1k[i])
        price_lat_us[i] = (time.perf_counter() - t0) * 1e6
    oracle_1k_s = time.perf_counter() - t_oracle_start

    n_scalar_solve = 500
    solve_lat_us = np.empty(n_scalar_solve, dtype=np.float64)
    clean_px_sample = [price_from_yield(bonds_1k[i], settles_1k[i]).clean_price for i in range(n_scalar_solve)]
    for i in range(n_scalar_solve):
        s_px = Settlement(settles_1k[i].settlement_date)
        t0 = time.perf_counter()
        _ = yield_from_price(bonds_1k[i], s_px, clean_px_sample[i])
        solve_lat_us[i] = (time.perf_counter() - t0) * 1e6

    print("--- Scalar Decimal Reference Latency (prec=64) ---")
    print(
        f"price_from_yield (N={n_scalar_price}): "
        f"p50={np.percentile(price_lat_us, 50):.1f} us | "
        f"p95={np.percentile(price_lat_us, 95):.1f} us | "
        f"p99={np.percentile(price_lat_us, 99):.1f} us | "
        f"mean={np.mean(price_lat_us):.1f} us | "
        f"throughput={n_scalar_price / oracle_1k_s:,.0f} bonds/sec"
    )
    print(
        f"yield_from_price (N={n_scalar_solve}): "
        f"p50={np.percentile(solve_lat_us, 50):.1f} us | "
        f"p95={np.percentile(solve_lat_us, 95):.1f} us | "
        f"p99={np.percentile(solve_lat_us, 99):.1f} us | "
        f"mean={np.mean(solve_lat_us):.1f} us"
    )
    print()

    # 2. Vectorized float64 batch throughput at 1k / 10k / 100k
    print("--- Vectorized NumPy float64 Batch Throughput ---")
    batch_1k_arrays_s = 0.0
    batch_1k_objs_s = 0.0
    for n in (1_000, 10_000, 100_000):
        arr = arr_10k if n == 10_000 else _generate_arrays(n, seed=SEED)
        if n == 1_000:
            arr = {k: v[:1_000] for k, v in arr_10k.items()}

        t0 = time.perf_counter()
        _ = _run_price_arrays(arr)
        dt_arrays = time.perf_counter() - t0

        b_objs, s_objs = (bonds_1k, settles_1k) if n == 1_000 else _arrays_to_objects(arr)
        t0 = time.perf_counter()
        _ = price_batch(b_objs, s_objs)
        dt_objs = time.perf_counter() - t0

        if n == 1_000:
            batch_1k_arrays_s = dt_arrays
            batch_1k_objs_s = dt_objs

        print(
            f"N={n:>7,}: "
            f"arrays={dt_arrays * 1e3:7.2f} ms ({n / dt_arrays:11,.0f} bonds/sec) | "
            f"objects={dt_objs * 1e3:7.2f} ms ({n / dt_objs:10,.0f} bonds/sec)"
        )
    print()

    # 3. Speedup vs Decimal oracle (measured at N=1,000 and N=10,000)
    bonds_10k, settles_10k = _arrays_to_objects(arr_10k)
    t0 = time.perf_counter()
    oracle_10k = [price_from_yield(bonds_10k[i], settles_10k[i]) for i in range(10_000)]
    oracle_10k_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    batch_10k = _run_price_arrays(arr_10k)
    batch_10k_arrays_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = price_batch(bonds_10k, settles_10k)
    batch_10k_objs_s = time.perf_counter() - t0

    print("--- Fast Path Speedup vs Decimal Oracle ---")
    print(
        f"N= 1,000: oracle={oracle_1k_s * 1e3:7.2f} ms | "
        f"arrays={batch_1k_arrays_s * 1e3:6.2f} ms ({oracle_1k_s / batch_1k_arrays_s:6.1f}x) | "
        f"objects={batch_1k_objs_s * 1e3:6.2f} ms ({oracle_1k_s / batch_1k_objs_s:5.1f}x)"
    )
    print(
        f"N=10,000: oracle={oracle_10k_s * 1e3:7.2f} ms | "
        f"arrays={batch_10k_arrays_s * 1e3:6.2f} ms ({oracle_10k_s / batch_10k_arrays_s:6.1f}x) | "
        f"objects={batch_10k_objs_s * 1e3:6.2f} ms ({oracle_10k_s / batch_10k_objs_s:5.1f}x)"
    )
    print()

    # 4. Parity error stats over 10,000 randomized bonds (I12)
    ref_dirty = np.array([float(r.dirty_price) for r in oracle_10k], dtype=np.float64)
    ref_clean = np.array([float(r.clean_price) for r in oracle_10k], dtype=np.float64)
    ref_acc = np.array([float(r.accrued_interest) for r in oracle_10k], dtype=np.float64)
    ref_dur = np.array([float(r.modified_duration) for r in oracle_10k], dtype=np.float64)
    ref_conv = np.array([float(r.convexity) for r in oracle_10k], dtype=np.float64)

    rel_dirty = np.abs(batch_10k.dirty_price - ref_dirty) / np.maximum(1.0, np.abs(ref_dirty))
    rel_clean = np.abs(batch_10k.clean_price - ref_clean) / np.maximum(1.0, np.abs(ref_clean))
    rel_dur = np.abs(batch_10k.modified_duration - ref_dur) / np.maximum(1e-12, np.abs(ref_dur))
    rel_conv = np.abs(batch_10k.convexity - ref_conv) / np.maximum(1e-12, np.abs(ref_conv))
    abs_acc = np.abs(batch_10k.accrued_interest - ref_acc)

    print("--- Fast Path vs Decimal Oracle Parity (N=10,000, tol <= 1e-9) ---")
    print(f"dirty_price  rel err: max={np.max(rel_dirty):.3e} | p99={np.percentile(rel_dirty, 99):.3e}")
    print(f"clean_price  rel err: max={np.max(rel_clean):.3e} | p99={np.percentile(rel_clean, 99):.3e}")
    print(f"mod_duration rel err: max={np.max(rel_dur):.3e} | p99={np.percentile(rel_dur, 99):.3e}")
    print(f"convexity    rel err: max={np.max(rel_conv):.3e} | p99={np.percentile(rel_conv, 99):.3e}")
    print(f"accrued      abs err: max={np.max(abs_acc):.3e} | p99={np.percentile(abs_acc, 99):.3e}")


if __name__ == "__main__":
    main()
