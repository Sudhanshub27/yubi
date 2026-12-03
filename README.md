# Yubi Challenge - Problem 1: High-Precision Bond Pricing Engine

## Run (one command, builds and runs end-to-end on sample data)
    make run

Other: `make test` (all tests in container), `make bench` (benchmarks), `make local` (no Docker).

## Architecture flow
1. **Load & Validate (`types.py`, `errors.py`)**: Parse bond and settlement CSV rows (`bonds.csv`, optional `demand.csv`) into frozen dataclasses (`Bond`, `Settlement`) with strict domain validation and typed exceptions.
2. **Schedule & Day-Count (`schedule.py`, `daycount.py`)**: Generate coupon and principal flows backward from maturity (`1/2/4/12`, end-of-month, odd first/last stubs, strictly post-settlement) and compute year fractions (`30/360`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT` ISDA).
3. **Reference Pricing & Yield Solver (`pricing.py`, `solver.py`)**: Street-convention `Decimal` (`prec=64` via `localcontext`) clean/dirty pricing, accrued interest, analytical modified duration, convexity, and safeguarded Newton-Raphson + bisection yield solver.
4. **Vectorized Fast Path (`batch.py`)**: Pure NumPy `float64` padded/masked `(N, M)` cash-flow pricing with deterministic left-to-right row accumulation (`np.cumsum`), matching the `Decimal` oracle within `1e-9` relative error.
5. **Demand Elasticity & Report (`elasticity.py`, `__main__.py`)**: Centered quadratic log-log demand estimation ($\ln Q = c_0 + c_1 u + c_2 u^2$), price elasticity, revenue-maximizing price ($|\varepsilon| = 1$), and `ROUND_HALF_EVEN` boundary-formatted CLI tables.

## Layout
src/bondengine/ (engine) | tests/ (unit, edge, invariant) | bench/ (benchmarks) | data/sample/ (eval data)
INVARIANTS.md is the contract; tests are named by invariant ID.
