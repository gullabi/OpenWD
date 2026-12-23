#!/usr/bin/env python3
"""Build the Lyman components (1s0 -> n = 2..4) of hydrogen in a magnetic field for the DAH model.

Energies are those of the bundled H2db stationary-state tracks (Schimeczek &
Wunner, DaRUS doi:10.18419/DARUS-2118, CC BY 4.0; spin-down, m > 0 from the
exact +4 m beta Ry). H2db's own Lyman dipole strengths are not in the bundled
files, so the strengths d_q = |<up|r_q|1s0>|^2 (a0^2) are computed with the
clean-room solver ``hydrogen_magnetic.py`` (infinite nuclear mass) on a grid of
fields; the same solver's energies are compared with the H2db tracks as a check
of the state labels. The output has the layout of the Paschen/Brackett subset
(archive sign of m, eighth label column = lower level 1).

usage: python tools/build_lyman_table.py [OUT.npz] [--report REPORT.json]
Prints, and writes to REPORT: the largest solver-H2db energy difference, the
change of f under a second mesh, the B -> 0 oscillator strengths, and at every
field the Thomas-Reiche-Kuhn sum over the solver's full box spectrum
(sum_up E d_q = 1 + q beta sum_up d_q, solver units; the pi sum is 1).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydrogen_magnetic as hm  # noqa: E402

from wd_spectra.magnetic_atomic import H2DB_REFERENCE_FIELD_MEGAGAUSS, read_h2db_energy_database  # noqa: E402

H2DB = Path(__file__).resolve().parents[1] / "src/wd_spectra/data/runtime/cache/h2db"
NMAX = 4  # n >= 5 lies below ~960 A, is weak, and its elongated states do not converge in this basis above ~100 MG
FIELDS = np.unique(np.round(np.concatenate((
    [1.0, 2.0, 3.0, 5.0, 7.0], np.arange(10.0, 100.0, 5.0), np.arange(100.0, 1001.0, 10.0))), 6))


def strengths(field, **mesh):
    """{(n, l, m): (E_up - E_1s [Ry], d)}, and per q the sums of E d and of d over the box spectrum."""
    beta = field * 1.0e6 / hm.B0_G
    H = hm.Hydrogen(beta, **mesh)
    E1, V1, l1 = H.block(0, 1)
    out, trk = {}, {}
    Z = np.kron(H.ang.mat(0, H.ang.ls(0, -1), 0, l1, lambda u: u), np.diag(H.r))
    for q in (-1, 0, 1):
        E, V, _ = H.block(q, 1 if q else -1)
        if q == 0:
            amp = V.T @ (Z @ V1[:, 0])
        else:
            x = H.xmat(0, 1)[:, 0] if q == 1 else H.xmat(-1, 1)[0, :]
            amp = np.sqrt(2.0) * x
        energy, d = 2.0 * (E - E1[0]), amp**2
        trk[q] = float(np.sum(energy * d))
        trk[q, "d"] = float(np.sum(d))
        for k, (n, l) in enumerate(hm.labels(q, 1 if q else -1, NMAX)):
            if n >= 2:
                out[n, l, q] = (float(energy[k]), float(d[k]))
    return out, trk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", nargs="?", default=str(H2DB / "lyman_components.npz"))
    ap.add_argument("--report")
    args = ap.parse_args()
    tracks = read_h2db_energy_database(H2DB / "h2db_balmer_subset.npz")
    mesh = dict(N=60, h=0.6, lmax=50)
    rows, report = {}, dict(energy=[], trk=[], convergence=[])
    for field in FIELDS:
        states, trk = strengths(field, **mesh)
        ground = tracks.spin_down_energy_rydberg(1, 0, 0, field)
        worst = 0.0
        for (n, l, m), (energy, d) in states.items():
            exact = tracks.spin_down_energy_rydberg(n, l, m, field) - ground
            if exact * d > 1.0e-3:
                worst = max(worst, abs(energy / exact - 1.0))
            rows.setdefault((n, l, m), []).append((field, exact, d, ground))
        report["energy"].append((float(field), worst))
        # [z,[H,z]] gives sum E d_0 = 1; for r_+-: sum E d_q = 1 + q beta sum d_q (Ry, a.u. of this solver)
        beta = field * 1.0e6 / hm.B0_G
        report["trk"].append((float(field), trk[0], trk[1] - beta * trk[1, "d"], trk[-1] + beta * trk[-1, "d"]))
    for field in (5.0, 100.0, 300.0, 600.0, 1000.0):
        a, b = strengths(field, **mesh)[0], strengths(field, N=70, h=0.5, lmax=64)[0]
        report["convergence"].append((field, max(abs(a[k][0] * a[k][1] - b[k][0] * b[k][1]) for k in a)))
    low = strengths(1.0, **mesh)[0]
    report["f_zero_field"] = {n: [sum(e * d for (k, _, m), (e, d) in low.items() if k == n and m == q)
                                  for q in (-1, 0, 1)] for n in range(2, NMAX + 1)}
    labels, offsets, table = [], [0], []
    for (n, l, m), track in sorted(rows.items()):
        parity = 1 if m else -1
        nu = [k for k in hm.labels(m, parity, NMAX)].index((n, l)) + 1
        labels.append((0, -m, 1, parity, 1, nu, n, 1))  # archive sign of m
        offsets.append(offsets[-1] + len(track))
        table += track
    table = np.asarray(table)
    np.savez_compressed(
        args.output, transition_labels=np.asarray(labels, dtype=np.int16), transition_offsets=np.asarray(offsets),
        transition_beta=table[:, 0] / H2DB_REFERENCE_FIELD_MEGAGAUSS, transition_energy_rydberg=table[:, 1],
        transition_dipole_strength=table[:, 2], transition_initial_energy_rydberg=table[:, 3],
        source="energies H2db doi:10.18419/DARUS-2118; strengths tools/build_lyman_table.py")
    print("tracks", len(labels), "fields", FIELDS.size, FIELDS[0], FIELDS[-1])
    print("largest energy difference to H2db (components with E d > 1e-3): %.2e" % max(x[1] for x in report["energy"]))
    print("largest TRK deviation:", max(abs(v - 1) for row in report["trk"] for v in row[1:]))
    print("largest change of E d with the second mesh:", max(x[1] for x in report["convergence"]))
    print("E d per q at 1 MG:", {n: np.round(v, 5).tolist() for n, v in report["f_zero_field"].items()})
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
