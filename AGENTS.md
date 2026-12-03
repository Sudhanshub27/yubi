# Project rules - Yubi Challenge Problem 1 (Bond Pricing Engine)

Read INVARIANTS.md before any change. It is the contract. Never edit it; propose changes in chat.

1. Python 3.11. stdlib + numpy only unless I approve. Every dependency pinned with == in requirements.txt.
2. Layout: src/bondengine/{types,errors,daycount,schedule,pricing,solver,batch,elasticity}.py. No business logic in __main__.py.
3. Reference path uses Decimal. Fast path uses numpy float64 and must match the reference within INVARIANTS tolerances.
4. No hardcoded prices/yields/dates or lookup tables of expected outputs. Fixtures from published references are OK with a source cited in a comment.
5. Deterministic: no unseeded randomness, wall-clock time, global mutable state, or mutable default args.
6. Tests first. Write failing tests for the invariant, then implement. Put the invariant ID in test names (test_I04_par_bond). Use hypothesis with derandomize=True.
7. Typed exceptions from errors.py. Never return NaN/inf silently.
8. Small diffs: one module per task. Run `PYTHONPATH=src pytest -q` and show the output before saying done.
9. Do not change Dockerfile or pins without telling me. If a dependency is added, pin it.
10. Keep `make run` under 60 seconds.
11. If you find a bug in your own earlier output, append a row to AI_LOG.md (symptom, root cause, fix).
12. Never write benchmark numbers by hand; they come from bench/bench.py output.
