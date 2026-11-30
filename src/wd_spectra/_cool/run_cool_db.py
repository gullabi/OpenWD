"""Run the dense-helium DB recipe from a cold start, then audit it independently.

``python -m wd_spectra._cool.run_cool_db TEFF --logg LOGG --output-root DIR``
is the worker that `run_model` starts for the ``"dense-db"`` workflow. It
solves the atmosphere with `dense_db_driver` into ``DIR/TEFF`` and audits it
with `audit_dense_spectrum` into ``DIR/audit/TEFF``; ``qualification.json``
there records whether the model passed. Both use the bundled HNC interaction
table and dense He- free-free table. This is not `compute_db`'s EOS. Local
material-domain guards stay active at every Teff; no saved atmosphere is
loaded and no EOS is substituted. A model that fails the audit is kept and
reported as unqualified; the command then exits with an error unless
``--allow-unqualified`` is given (`run_model` passes it and reads the
qualification itself).
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

_DATA = Path(__file__).resolve().parent.parent / "data/runtime"
INTERACTION_TABLE = _DATA / "cool-models/molecular-hnc-electron-domain-table.npz"
HELIUM_MINUS_TABLE = _DATA / "cache/dense-eos/he-minus-ff-rogers-young.npz"


def commands(temperature, output, *, logg=8.):
    """Worker and audit command lines for one Teff and log g."""
    output = Path(output).resolve()
    tables = ["--interaction-table", str(INTERACTION_TABLE), "--dense-heminus-ff", str(HELIUM_MINUS_TABLE)]
    solve = [sys.executable, "-m", "wd_spectra._cool.dense_db_driver", str(temperature),
             "--logg", str(logg), "--output-root", str(output)] + tables
    audit = [sys.executable, "-m", "wd_spectra._cool.audit_dense_spectrum",
             str(output / str(temperature)), "--expected-logg", str(logg),
             "--output", str(output / "audit" / str(temperature))] + tables
    return solve, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("temperature", type=int)
    parser.add_argument("--logg", type=float, default=8., help="requested log10 surface acceleration in cgs")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allow-unqualified", action="store_true",
                        help="exit normally when the audit fails; the outputs are kept either way")
    args = parser.parse_args()
    if args.temperature <= 0:
        parser.error("temperature must be positive")
    if not math.isfinite(args.logg):
        parser.error('logg must be finite')
    for table in (INTERACTION_TABLE, HELIUM_MINUS_TABLE):
        if not table.is_file():
            parser.error(f"{table} is missing; no substitute table is used")
    case = args.output_root / str(args.temperature)
    audit = args.output_root / "audit" / str(args.temperature)
    if case.exists() or audit.exists():
        parser.error("choose a new output directory; existing results are never overwritten")
    from wd_spectra.models import DBConfig
    from wd_spectra.models.selection import _DENSE_DB_TESTED_TEFF
    DBConfig(effective_temperature=args.temperature, logg=args.logg, quality='production')
    print("Dense-helium DB. Tested cold starts at log g = 8: "
          + ", ".join(map(str, _DENSE_DB_TESTED_TEFF)) + " K (docs/tested-temperature-ranges.md). "
          f"Requested Teff={args.temperature} K, log g={args.logg:g}; untested points must pass the same "
          "numerical audit.", flush=True)
    for command in commands(args.temperature, args.output_root, logg=args.logg):
        subprocess.run(command, check=True)
    qualified = json.loads((audit / "qualification.json").read_text())
    if qualified["numerically_qualified"] is not True:
        message = "Numerical qualification FAILED. Outputs retained for diagnosis; no replacement used."
        if not args.allow_unqualified:
            raise SystemExit(message)
        print(message, flush=True)
        return
    print("Declared-equation numerical checks passed; this is not full-physics or depth-grid validation.", flush=True)


if __name__ == "__main__":
    main()
