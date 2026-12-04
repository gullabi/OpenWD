# DQ fixed-state spectral control

`j1235-fixed.npz` contains the 41-layer atmosphere and 79 unscaled flux samples
from the independently qualified J1235 research cold run of 2026-09-17.
`manifest.json` records parameters and source/output checksums.

Its structure seeds the C–A A/B comparison in `test_dq_ca.py`; its flux is
no longer compared by a test (the historical control was pruned 2026-10-28). It is not observed data, is not
proof of physical accuracy, and never initializes a cold-start test.
`test_j1235_public_true_cold_and_independent_spectrum` starts from parameters
alone and is separately marked as a slow canary.

`j1311-completed-fixed.npz` preserves all 30,000 optical samples from the
pre-promotion 2024 C–A + completed-Swan warm model. Its independent broad-band
check passed the unchanged luminosity tolerance; production packaging reproduces
its spectrum bit-for-bit. `completed-manifest.json` records the source hashes.
This separate fixture protects the new default without replacing the historical
control. Rebuild with `tools/build_dq_completed_regression.py --source
results/dq-continuum-followup/j1311-combined-warm --output NEW_DIRECTORY`.

## Re-approval 2026-10-01 (physics revision `openwd-0.1.3-qmhd-undoubled-v5-flux-conserving`)

Both flux arrays were recomputed on the unchanged stored structures with the
current code and re-approved by the user. The previous hashes are recorded
under `reapprovals` in each manifest. The changes come from the shared
metal-line physics of the 2026-09-30 DZ audit, attributed by reverting one
change at a time on the J1311 structure:

- J1311 (5529 K): flux falls by 20% at 3800-4000 A and 12% at 4000-4500 A,
  and by about 1-2% redward of 4500 A. This is entirely the compiled
  line-kernel change from a wavelength-symmetric pseudo-Voigt to an exact
  Voigt profile in frequency, as impact theory defines it. The far red wings
  of strong UV carbon lines carry (lambda/lambda0)^2 more opacity (about 2.6x
  at 4000 A for C I 2479 A). Reverting the dense-He ionization shift or the
  ground-term photoionization fix changes nothing. Against the SDSS spectrum
  (Blouin & Dufour 2019 extraction, red-normalized, 10 A smoothing) the RMS
  improves from 0.086 to 0.062. The published Blouin & Dufour model reaches
  0.050. The impact approximation in such distant wings remains the main
  uncertainty.
- J1235 (9347 K): under 1% at 2000-100000 A, plus 25-30% less flux at 1000-1100 A.
  The far-UV change is consistent with C I Verner photoionization now
  applied to the whole ground term.

## Re-approval 2026-10-23 (cool-DZ release)

Both flux arrays were recomputed on the unchanged stored structures and
re-approved by the user (capture script removed 2026-10-29; see git history).
The previous hashes are recorded under `reapprovals` in each manifest. The
change was bisected to one commit, 41a6cde: He-REOS.3 now interpolates its
non-ideal part smoothly (C1) between isotherms. The previous linear-in-log T
interpolation was piecewise constant in its derivatives, with ~30% jumps in
nabla_ad at the isotherms, and DQ models share that equation of state.

- J1311 (5529 K): band-integrated flux falls by 0.8% at 3500-4000 A, 0.4% at
  4000-4500 A and 0.2-0.3% redward. The largest single-sample change is 6.4%.
- J1235 (9347 K): at most 0.015% anywhere.

## Re-approval 2026-10-29 (DQ shared-solver release)

Both flux arrays were recomputed on the unchanged stored structures with the
merged release code (user-approved). Previous hashes are under `reapprovals`.

- J1311 (5529 K): flux rises by 24% at 3500-4000 A, 12% at 4000-4500 A and
  1% at 4500-5500 A, and falls by 0.8% at 5500-7000 A. Turning the C I red-wing
  Boltzmann bound off on the same structure gives +27% / +14% / +1.7% / +0.7%
  for the bound alone. The far red Lorentz wings of the UV C I lines had been
  the main blue-optical opacity. The Rogers-Young dense He- ff table (no
  1/|eps|^2) and the ideal-excess He-REOS.3 interpolant together change the
  flux by -1 to -2.5%.
- J1235 (9347 K): at most 0.15% anywhere.

Then, the same day, DQ adopted the DZ partial-wave He- free-free below John's
0.5063-micron edge in place of the Carbon et al. (1969) fit (user-approved):

- J1311: +6.5% at 3500-4000 A, +4.3% at 4000-4500 A, +0.4% at 4500-5500 A,
  unchanged redward of 5063 A.
- J1235: +10% at 1000-3000 A, +2.8% at 3500-4000 A, +1.9% at 4000-4500 A,
  unchanged redward of 5063 A.

## Re-approval 2026-11-10 (audit fixes)

The J1311 flux array was recomputed on the unchanged stored structure
(user-approved) by `research/capture_audit_fix_controls.py` (removed; in git
history at commit e631345); the previous hash
is under `reapprovals`. The C2 dissociation constant now uses the 12C2
reduced mass m(12C)/2 = 6 u instead of six hydrogen masses, so the
dissociation constant K falls by 1.18% and n(C2) rises by the same amount
where carbon is mostly atomic. The Swan bands deepen: band-integrated flux
falls by 0.2-0.5% at 3500-7000 A (at most 1.3% in one sample), about a
0.005 dex change in C/He. Using the 12C
mass in the density as well changes nothing on this structure. J1235's flux is
not compared by any test and was not recaptured.
