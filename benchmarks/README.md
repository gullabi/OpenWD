# Contained solver benchmarks

The LTE benchmark measures a single Jacobian at a fixed initial state. It does
not solve a cold atmosphere or certify model convergence. Both variants use
the current checkout: `baseline` disables the relevant reuse option and
`candidate` enables it. Build the native extension and install the bundled
model data normally before running. The benchmarks do not download data.

Pin numerical threads and run commands serially on an otherwise idle machine:

```sh
export OPENWD_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=src
python benchmarks/benchmark_lte_probe_reuse.py --case daz --samples 5 > /tmp/daz-reuse.json
```

The LTE script supports DA, DB, DAZ, DZ and D6. Its default fixture has eight
depths, 80 continuum points and at most 16 structure metal lines. It excludes
fixture construction and warmup, alternates the variant order, reports
material-call counts and checks residual/Jacobian equality.

For external wall limits, `run_bounded_solver_screen.py` accepts a JSON list:

```json
[
  {
    "name": "daz-reuse",
    "command": ["python", "benchmarks/benchmark_lte_probe_reuse.py", "--case", "daz", "--samples", "3"],
    "timeout_seconds": 120
  }
]
```

```sh
python benchmarks/run_bounded_solver_screen.py --plan /tmp/solver-plan.json --output /tmp/solver-screen
```

This POSIX runner pins threads, executes commands serially in the checkout,
captures stdout/stderr, terminates a timed-out process group and records source
hashes before and after execution. Use a fresh output directory to preserve
earlier evidence. A zero return code confirms command completion and unchanged
numerical source; inspect the benchmark's equivalence and provenance fields
separately.

## Other benchmarks

`benchmark_hot_paths.py` times the Balmer opacity and
`benchmark_stark_profiles.py` compares the native and NumPy Stark-manifold
profiles; [performance](../docs/development/performance.md#benchmarks) gives
the commands. Archived qualification runs of the solver cache and the
preconditioner flux handoff are in
[solver cache](../docs/development/history/solver-cache-2026-10-07.md) and
[preconditioner handoff](../docs/development/history/preconditioner-handoff-2026-10-09.md).
