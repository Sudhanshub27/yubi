# INVARIANTS (source of truth; agent must not edit this file)

Conventions: street-convention price/yield; settlement-date pricing; face 100 unless stated.
Day-counts supported: 30/360 (US bond basis), 30E/360, ACT/360, ACT/365F, ACT/ACT (ISDA).
Internal precision: Decimal reference path (prec >= 50). Fast path: numpy float64.
Rounding: only at the output boundary, one documented rule (ROUND_HALF_EVEN). Never round mid-calculation.

## Schedule
- I01 Dates strictly increase; last date == maturity; every cash flow date > settlement date.
- I02 Principal flows sum to face; each regular coupon == face * rate / frequency; odd first/last coupon handled explicitly (not silently dropped).

## Day-count
- I03 Each convention matches independently published reference examples (cite source in test comment); ACT/ACT handles leap years and periods straddling Feb 29.

## Pricing
- I04 Par: coupon == yield on a coupon date => clean price == 100 (tol 1e-10).
- I05 dirty == clean + accrued (exact Decimal equality in reference path).
- I06 Accrued == 0 on a coupon date; 0 <= accrued <= one coupon; non-decreasing within a period.
- I07 Price strictly decreasing in yield over the valid yield domain.
- I08 Round-trip: yield_from_price(price_from_yield(y)) == y (tol 1e-10 reference, 1e-8 fast).
- I09 Zero-coupon bonds price correctly (no division-by-zero, no special-case hacks that break other cases).

## Risk
- I10 Modified duration matches central finite difference of price (tol 1e-6 relative); convexity > 0 for plain bullets.

## Determinism / Parity
- I11 Same input => bit-identical output (no unseeded randomness, wall-clock, or global state).
- I12 Fast path vs Decimal oracle: relative error <= 1e-9 over >= 10,000 randomized bonds.
- I13 Batch result for N bonds == N scalar calls; result independent of input order.

## Robustness
- I14 Invalid input (settlement >= maturity, frequency not in {1,2,4,12}, unknown day-count, price <= 0, yield <= -frequency) raises a typed error. NaN/inf is never returned silently.
- I15 Yield solver converges or raises ConvergenceError; never returns a wrong value silently (Newton with bracketing fallback).

## Elasticity
- I16 Elasticity is computed from supplied demand data (no constants/lookup). Estimated elasticity is negative for normal demand data; revenue-maximizing price occurs where |elasticity| == 1 (tol documented).

## Reproducibility
- I17 `make run` completes in < 180 s from a clean clone; all deps pinned with ==.
