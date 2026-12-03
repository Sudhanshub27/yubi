# Problem 1 - High-Precision Bond Pricing Engine
**Candidate Name:** Sudhanshu Batra
**Institution & Roll Identifier:** VIT | 23BBS0133
**GitHub Repository Link:** https://github.com/Sudhanshub27/yubi
**Target Commit Hash:** b2e958cd7f87d1acea421a48fea116d3349ee821

<!-- HARD LIMIT: 800 words total. Fill numbers from bench/bench.py output only. -->

## 1. Problem Definition
Fixed-income pricing must balance audit-grade precision against portfolio throughput. Binary floating-point shortcuts drift across fractional coupon stubs, leap years, and yield root-finding, whereas scalar `Decimal` loops stall on large books. This engine implements street-convention bond pricing, analytical risk, yield solving, and demand-elasticity optimization under `INVARIANTS.md` (`I01`–`I17`), pairing a 64-digit `Decimal` oracle with a vectorized NumPy `float64` fast path.

## 2. Solution Approach with Usecase
A primary-issuance or fixed-income desk uses the engine step-by-step:
1. Supply portfolio (`bonds.csv`) and optional demand (`demand.csv`) observations to `make run`.
2. Validate term sheets (`types.py`, `errors.py`) and generate post-settlement cash-flow schedules (`schedule.py`, `daycount.py`).
3. Price via the vectorized NumPy fast path (`batch.py`) or 64-digit `Decimal` oracle (`pricing.py`, `solver.py`), then fit per-bond demand curves (`elasticity.py`) to report clean/dirty price, accrued interest, duration, convexity, elasticity, and revenue-maximizing price.

*Trade-off & Rationale:* Keeping a pure `Decimal` oracle alongside a `float64` NumPy matrix engine gives 59x–75x speedups on large portfolios while continuously proving `< 1e-15` relative error parity.

## 3. User Interface Design
The thin CLI (`python -m bondengine --input <bonds.csv> [--demand <demand.csv>]`, executed by `make run`) contains no business logic. It loads CSVs, runs batch valuation and demand analysis, rounds strictly at the output boundary (`ROUND_HALF_EVEN`), and prints aligned tables.

## 4. System Architecture & Technical Approach
`src/bondengine/` contains eight single-purpose modules: `errors.py` (typed hierarchy under `BondEngineError`), `types.py` (frozen `Bond`, `Settlement`, `CashFlow`, `DayCount`), `daycount.py` (`30/360` US, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT` ISDA), `schedule.py` (backward generation for `{1,2,4,12}`, EOM, odd first/last stubs), `pricing.py`, `solver.py` (duration-weighted guess, exponential bracketing on `(-frequency, +inf)`, `rtsafe` Newton+bisection), `batch.py` (columnar NumPy schedules and `(N, M)` matrix discounting), and `elasticity.py` (centered quadratic log-log OLS on $[1, u, u^2]$, $u = \ln P - \overline{\ln P}$).

## 5. Invariants, Concurrency & Edge Conditions
All 65 tests (`tests/`) verify `I01`–`I17`, including `derandomize=True` Hypothesis suites (5,000 yield round-trips, 10,000 batch parity bonds). Both `price_batch` and `yield_batch` run vectorized in NumPy `float64`. For exact `I05` (`dirty == clean + accrued`), `clean` uses 56-digit precision and `dirty` uses 128-digit exact addition, yielding exact equality in `prec=64`. For bit-identical `I13` (`batch == N scalar calls`, permutation invariance), `batch.py` uses `np.cumsum(x, axis=1)[:, -1]` rather than `np.sum`. Degenerate `30/360` 1-day `30th->31st` periods raise `ConvergenceError` in `solver.py`. Immutability and `localcontext()` ensure thread safety.

## 6. Empirical Benchmarks & Performance Metrics
Docker (`Python 3.11.9`, `NumPy 1.26.4`, Linux x86_64, `13th Gen Intel Core i5-13420H`, 12 cores, `seed=20261203`, maturities 60d–15y, ~10% zero-coupon):
- **Scalar Decimal (`prec=64`)**: `price_from_yield` ($N=1{,}000$) `p50=705.2 us`, `p95=5099.2 us`, `p99=8329.5 us`, `mean=1317.2 us` (`758 bonds/sec`); `yield_from_price` ($N=500$) `p50=1028.1 us`, `p95=2313.1 us`, `p99=6219.6 us`, `mean=1248.9 us`.
- **Vectorized Batch**:
  - `N=1,000`: `20.42 ms` (`48,968 bonds/sec`) arrays / `17.60 ms` (`56,828 bonds/sec`) objects (**64.6x / 74.9x** vs oracle `1318.59 ms`).
  - `N=10,000`: `188.27 ms` (`53,115 bonds/sec`) arrays / `176.34 ms` (`56,709 bonds/sec`) objects; parity timing `169.90 ms` arrays (**71.2x** vs oracle `12094.07 ms`) and `205.21 ms` objects (**58.9x**).
  - `N=100,000`: `2450.09 ms` (`40,815 bonds/sec`) arrays / `2397.88 ms` (`41,703 bonds/sec`) objects.
- **Oracle Parity (`N=10,000`, `tol <= 1e-9`)**: max rel error `9.850e-16` (`dirty_price`), `1.002e-15` (`clean_price`), `1.181e-15` (`mod_duration`), `1.526e-15` (`convexity`); max abs error `2.842e-14` (`accrued`).

## 7. Trade-Off Analysis & Scalability Limits
`Decimal(prec=64)` avoids binary rounding drift at a ~60–70x throughput cost vs `float64`. Dense `(N, M)` matrix padding uses $O(N \cdot M_{\max})$ memory; at **10× scale (`1M` bonds)**, mixing 30-year monthly bonds ($M=360$) with short maturities inflates dense matrices to ~2.9 GB (~24 s runtime) while Python `Bond` object marshaling dominates ingestion. Remediation: bucket bonds by $M$ before padding, ingest Arrow/NumPy columns directly, and shard batches across worker processes.

## 8. AI Assistance Audit Log
- **Tools Used**: Antigravity (Gemini) for code generation, property-test authoring, and benchmark verification.
- **Bug Caught & Fixed**: In `batch.py`, `np.sum(pv, axis=1)` caused a 1-ULP (`~1e-14`) mismatch between scalar (`N=1`) and batch (`N>1`) pricing (`I13`), because NumPy dispatches `N=1` contiguous reductions to pairwise summation and `N>1` to sequential strided summation. Fixed by `_row_sum(x) = np.cumsum(x, axis=1)[:, -1]`, enforcing identical left-to-right accumulation and guarded by `test_I11_I13_*`.
