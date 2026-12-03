# Problem 1 - High-Precision Bond Pricing Engine
**Candidate Name:** <Full Name>
**Institution & Roll Identifier:** VIT | <Roll Number>
**GitHub Repository Link:** <URL>
**Target Commit Hash:** <SHA>

<!-- HARD LIMIT: 800 words total. Fill numbers from bench/bench.py output only. -->

## 1. Problem Definition
Fixed-income pricing must balance audit-grade precision against portfolio throughput. Binary floating-point shortcuts drift across fractional coupon stubs, leap years, and yield root-finding, whereas scalar `Decimal` loops stall on large books. This engine implements street-convention bond pricing, analytical risk, yield solving, and demand-elasticity optimization under `INVARIANTS.md` (`I01`–`I17`), pairing a 64-digit `Decimal` oracle with a vectorized NumPy `float64` fast path.

## 2. Solution Approach with Usecase
A fixed-income desk or primary-issuance platform pricing thousands of bullet bonds—and setting issue prices against investor demand—requires both exact reference auditability and batch speed:
- **Decimal Oracle (`pricing.py`, `solver.py`)**: Computes fractional first period $w$, accrued interest, clean/dirty price, duration, convexity, and safeguarded Newton-bisection yield solving in isolated `localcontext(prec=64)` without mid-calculation rounding.
- **Vectorized Fast Path (`batch.py`)**: Evaluates backward schedules and all five day-counts (`30/360` US, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT` ISDA) as `(N, M)` padded/masked `float64` matrices without per-bond Python loops.
- **Elasticity (`elasticity.py`)**: Fits centered quadratic log-log demand per bond to evaluate $d\ln Q / d\ln P$ and solve $|\varepsilon| = 1$.

## 3. User Interface Design
The thin CLI (`python -m bondengine --input <bonds.csv> [--demand <demand.csv>]`, executed by `make run`) contains no business logic. It loads CSV inputs, runs batch valuation and optional demand analysis, rounds outputs via `ROUND_HALF_EVEN` at the boundary, and prints aligned pricing and elasticity tables.

## 4. System Architecture & Technical Approach
`src/bondengine/` contains eight single-purpose modules: `errors.py` (typed hierarchy under `BondEngineError`), `types.py` (frozen `Bond`, `Settlement`, `CashFlow`, `DayCount`), `daycount.py`, `schedule.py` (backward generation for `{1,2,4,12}`, EOM, odd first/last stubs), `pricing.py`, `solver.py` (duration-weighted guess, exponential bracketing on `(-frequency, +inf)`, `rtsafe` Newton+bisection), `batch.py` (columnar NumPy schedules and matrix discounting), and `elasticity.py` (OLS on $[1, u, u^2]$, $u = \ln P - \overline{\ln P}$).

## 5. Invariants, Concurrency & Edge Conditions
All 59 tests (`tests/`) verify `I01`–`I17`, including `derandomize=True` Hypothesis suites (5,000 yield round-trips, 10,000 batch parity bonds). For exact `I05` (`dirty == clean + accrued`), `clean` uses 56-digit precision and `dirty` uses 128-digit exact addition, giving exact equality in `prec=64`. For bit-identical `I13` (`batch == N scalar calls`, permutation invariance), `batch.py` uses `np.cumsum(x, axis=1)[:, -1]` rather than `np.sum` (which switches between pairwise `N=1` and strided `N>1` summation). Degenerate `30/360` 1-day `30th->31st` periods raise `ConvergenceError` in the solver. Immutability and `localcontext()` ensure thread safety.

## 6. Empirical Benchmarks & Performance Metrics
Docker environment (`Python 3.11.9`, `NumPy 1.26.4`, Linux x86_64, `13th Gen Intel Core i5-13420H`, 12 cores, `seed=20261203`, maturities 60d–15y, ~10% zero-coupon):
- **Scalar Decimal (`prec=64`)**: `price_from_yield` ($N=1{,}000$) `p50=705.2 us`, `p95=5099.2 us`, `p99=8329.5 us`, `mean=1317.2 us` (`758 bonds/sec`); `yield_from_price` ($N=500$) `p50=1028.1 us`, `p95=2313.1 us`, `p99=6219.6 us`, `mean=1248.9 us`.
- **Vectorized Batch**:
  - `N=1,000`: `20.42 ms` (`48,968 bonds/sec`) arrays / `17.60 ms` (`56,828 bonds/sec`) objects (**64.6x / 74.9x** vs oracle `1318.59 ms`).
  - `N=10,000`: `188.27 ms` (`53,115 bonds/sec`) arrays / `176.34 ms` (`56,709 bonds/sec`) objects; parity timing `169.90 ms` arrays (**71.2x** vs oracle `12094.07 ms`) and `205.21 ms` objects (**58.9x**).
  - `N=100,000`: `2450.09 ms` (`40,815 bonds/sec`) arrays / `2397.88 ms` (`41,703 bonds/sec`) objects.
- **Oracle Parity (`N=10,000`, `tol <= 1e-9`)**: max rel error `9.850e-16` (`dirty_price`), `1.002e-15` (`clean_price`), `1.181e-15` (`mod_duration`), `1.526e-15` (`convexity`); max abs error `2.842e-14` (`accrued`).

## 7. Trade-Off Analysis & Scalability Limits
`Decimal(prec=64)` eliminates binary rounding drift at a ~60–70x throughput penalty versus `float64`. Dense `(N, M)` matrix padding in `batch.py` allocates $O(N \cdot M_{\max})$ memory, so mixing one 30-year monthly bond ($M=360$) with short bonds pads every row; length-bucketing would mitigate this at $N > 10^6$. Quadratic log-log OLS in `elasticity.py` solves $|\varepsilon|=1$ analytically when $c_2 < 0$, assuming locally log-concave demand.

## 8. AI Assistance Audit Log
