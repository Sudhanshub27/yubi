# AI Assistance Audit Log
Tools used: Antigravity (model: <fill in>), Claude (planning/review).

Log every AI mistake the moment you notice it. SUBMISSION.md section 8 needs at least one.

| # | Module | What the AI got wrong (symptom) | Root cause (your diagnosis) | Fix + test that now guards it |
|---|--------|---------------------------------|-----------------------------|-------------------------------|
| 1 | `test_daycount.py`, `test_schedule.py` | Hypothesis/unit assertions failed comparing `prec=64` outputs against `prec=28` expressions, and asserted `coupon_amount > 0` for `2000-01-30` to `2000-01-31` under `30/360`. | Expected values in tests used Python's default 28-digit Decimal context instead of `PRECISION=64`, and `30/360` yields 0 days between the 30th and 31st of the same month. | Wrapped expected Decimal computations in `localcontext(prec=PRECISION)` and guarded `coupon_amount > 0` on `day_count_days > 0` in `test_I01_I02_schedule_invariants_property`. |
| 2 | `batch.py` | Batch output differed from scalar (`N=1`) call by 1 ULP (`~1e-14`), failing exact `I13` equality. | `np.sum(x, axis=1)` uses pairwise reduction when `shape[0] == 1` (`N=1`) and sequential strided reduction when `N > 1`. | Replaced `np.sum(..., axis=1)` with `_row_sum(x) = np.cumsum(x, axis=1)[:, -1]` for bit-identical left-to-right accumulation across `N=1`, `N>1`, padding, and permutations; guarded by `test_I11_I13_*`. |
