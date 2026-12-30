# DAH: magnetic hydrogen atmospheres

[Model guide](README.md) · [Getting started](../getting-started.md)

`DAHConfig` predicts the disk-integrated optical spectrum of a magnetic,
pure-hydrogen white dwarf. The field is uniform or an offset dipole. OpenWD
by default computes the spectrum on a nonmagnetic DA atmosphere at the same Teff and
log g. Each surface element has its own field strength and direction, and
the emergent intensities are summed over the visible disk.

## Run it

This example uses the published parameters of J1007+1237
([Hardy et al. 2023](https://doi.org/10.1093/mnras/stad196)):

```python
import numpy as np
from wd_spectra import DAHConfig, run_model

config = DAHConfig(
    effective_temperature=18_687, logg=8.04,
    magnetic_field_megagauss=6.13,       # polar field of the undisplaced dipole
    field_geometry="dipole", dipole_inclination_deg=71,
    dipole_offset_radius=(0.0, 0.0, 0.30),
    quality="production",
)
run = run_model(
    config, "results/j1007",  # must be a new directory
    wavelength=np.arange(3600.0, 7100.01, 0.5),
    require_convergence=True,
)
spectrum = run.spectrum  # surface F_lambda, vacuum Angstrom
```

A model takes a few minutes on a laptop. Wavelengths must lie in
1000–10500 Å. Outside 3400–8000 Å the range is an extension: the optional
Paschen/Brackett components were selected for 3400–8000 Å only, and Lyman lines are
absent unless `include_lyman_lines=True`. The output is surface F_λ in erg s⁻¹ cm⁻² Å⁻¹.

| `quality` | Depth points | Use |
| --- | --- | --- |
| `"quick"` | 20 | Interface test only. Not a converged model. |
| `"standard"` | 40 | Exploration. |
| `"production"` | 100 | Science use. Used for the paper figure. |

The command-line equivalent is:

```sh
python examples/one_shot_dah.py --teff 18687 --logg 8.04 \
    --field-mg 6.13 --geometry dipole --inclination 71 --offset 0 0 0.30 \
    --quality production --require-convergence --output results/j1007-cli
```

`examples/dah_paper.py` runs any of the eight paper objects at fixed
parameters. Add `--prescription default` to reproduce the paper figure.
Without it, the script uses `paper_dah_config` (see
[Other physics options](#other-physics-options)).

## Options

| Field | Default | Meaning |
| --- | --- | --- |
| `effective_temperature` | `16700.0` | Teff in K; accepted range 5000–40,000 K. |
| `logg` | `8.07` | log10 of surface gravity in cm s⁻²; accepted range 7.0–9.5. |
| `magnetic_field_megagauss` | `0.325` | Uniform field strength, or the polar field of the undisplaced dipole. |
| `field_geometry` | `"uniform"` | `"uniform"` or `"dipole"`. |
| `field_angle_deg` | `None` | Uniform field only. `None` averages over isotropic directions; a number fixes the angle to the line of sight. |
| `field_strength_definition` | `"dipole-polar"` | `"visible-mean"` normalizes a dipole to its projected-area mean field instead. |
| `dipole_inclination_deg` | `60.0` | Angle between the dipole axis and the line of sight. |
| `dipole_offset_radius` | `(0, 0, 0)` | Dipole displacement (a_x, a_y, a_z) in stellar radii; z along the dipole axis, line of sight in the x–z plane. |
| `quality` | `"standard"` | Numerical resolution (see above). |
| `disk_field_bins` | `21` | Number of field bins for the disk sum. `None` keeps every surface cell. |
| `disk_component_drift_angstrom` | `None` | Builds dipole field bins from a limit on component wavelength drift. Use about 16 Å at high fields. Slower. See the [quadrature note](../development/history/dah-disk-quadrature-2026-10-08.md). |
| `polarized_transfer` | `"scalar-stokes-i"` | `"full-stokes-iquv"` solves full polarized transfer. |
| `return_stokes` | `False` | Return Q, U and V (see [Polarized output](#polarized-output)). |
| `mixing_length_alpha` | `None` | `None`: ML2/α = 0.7 below a mean visible field of 0.05 MG, radiative above. A number forces ML2 with that α. |

## Physics

- **Structure.** By default a nonmagnetic DA atmosphere from the shared Newton solver,
  with the DA opacities. Convection is off when the mean visible field
  exceeds 0.05 MG ([Tremblay et al. 2015](https://doi.org/10.1088/0004-637X/812/1/19);
  [Gentile Fusillo et al. 2018](https://doi.org/10.1093/mnras/stx2584)).
  The convergence certificate applies to this nonmagnetic structure.
- **Line components.** Below 1 MG, Hα–H22 split into normal Zeeman triplets.
  Above 1 MG, Hα–H12 use the wavelengths and strengths of the H2db database
  ([Schimeczek & Wunner 2014](https://doi.org/10.1016/j.cpc.2013.09.023);
  [H2db data](https://doi.org/10.18419/DARUS-2118)). π components absorb in
  proportion to sin²ψ and σ± components to (1 + cos²ψ)/2, where ψ is the
  angle between the field and the ray.
- **Line profiles.** Each component has the Kurucz/Griem Stark profile
  ([Kurucz 1970](https://articles.adsabs.harvard.edu/pdf/1970SAOSR.309.....K)),
  as in [Moss et al. (2024)](https://doi.org/10.1093/mnras/stad3825). The
  component strengths are normalized so that their sum equals the zero-field
  line strength.
- **Continuum and EOS above 1 MG.** Each surface element solves a magnetic
  Saha/Hummer–Mihalas equilibrium on the fixed temperature–pressure
  structure. It includes Landau-quantized free charges, field-dependent bound
  energies and centred-motion transverse masses. H I bound–free opacity for
  n = 1–8 uses rigid-wavefunction (RWA) photoionization cross sections
  ([Rohrmann 2026](https://doi.org/10.1051/0004-6361/202658917)). At or below
  1 MG the zero-field EOS and continuum apply. Cyclotron absorption is not
  included.
- **Transfer.** Scalar Stokes I by default, with the angle-weighted π and σ±
  opacities. Full IQUV transfer is optional.

## Results at published parameters

The eight objects below have fixed published parameters, ordered by polar
field. J1018+0111 and J2247+1456 are from
[Vera-Rueda & Rohrmann (2024)](https://doi.org/10.1051/0004-6361/202449627);
the others are from [Hardy et al. (2023)](https://doi.org/10.1093/mnras/stad196).

| Object | Teff (K) | log g | B_p (MG) | i (deg) | (a_x, a_y, a_z) |
| --- | ---: | ---: | ---: | ---: | --- |
| J1007+1237 | 18687 | 8.04 | 6.13 | 71 | (0, 0, 0.30) |
| J1034+0327 | 15756 | 8.80 | 11.17 | 77 | (0, 0, 0.09) |
| J1154+0117 | 29316 | 8.90 | 35.53 | 87 | (0, 0, −0.23) |
| J2149−0728 | 22642 | 8.37 | 45.09 | 66 | (0, 0, 0.17) |
| J1254+5612 | 12870 | 8.58 | 60.43 | 62 | (0, 0, 0.18) |
| J1018+0111 | 10500 | 8.00 | 108.12 | 60 | (0, 0.07, 0.10) |
| J1351+5419 | 13937 | 8.43 | 368.52 | 34 | (0, 0, 0.07) |
| J2247+1456 | 19000 | 8.00 | 437.10 | 10 | (0, 0, −0.15) |

[![Observed and OpenWD spectra of eight DAHs, with a smooth correction](../assets/dah-paper-rescaled.png)](../assets/dah-paper-rescaled.pdf)

**Eight DAHs, paper version.** Observed SDSS spectra and OpenWD predictions
(default physics), in relative f_ν. Models are convolved to the instrumental
resolution and scaled to the data over 5200–6100 Å. A low-order polynomial
fitted to the observed/model ratio absorbs flux-calibration and reddening
errors. The J1034+0327 spectrum is first recalibrated to SDSS and Pan-STARRS
photometry. Agreement is good below about 100 MG and worse above.
[PDF](../assets/dah-paper-rescaled.pdf).

[![Observed and OpenWD spectra of eight DAHs, single flux scale](../assets/dah-paper-unscaled.png)](../assets/dah-paper-unscaled.pdf)

**The same comparison with one flux scale per object** and no polynomial
correction. Use this version to judge the continuum.
[PDF](../assets/dah-paper-unscaled.pdf).

Fixed-state checks compare the public default on all eight stars and the
paper prescription on three representative stars with the
[current regression controls](../../tests/data/approved_regressions/README.md).
Separate J1007 and J1254 cold canaries calculate new atmospheres and require
the equilibrium checks and absolute-flux agreement.
`research/validate_dah_observed.py` runs cold-start models of the observed
validation targets at their published parameters and scores them against the
bundled spectra.

## Other physics options

| Field | Default | Meaning |
| --- | --- | --- |
| `include_rwa_photoionization` | `True` | RWA bound–free opacity above 1 MG. |
| `include_magnetic_eos` | `True` | Magnetic Saha/HM equilibrium above 1 MG. |
| `include_centered_motion` | `True` | Transverse-mass weighting in the EOS and RWA populations, for n ≤ 5; above, the second-order mass formula fails and the weight is 1. |
| `include_finite_nuclear_mass` | `False` | H2db component positions for a finite proton mass: tracks read at β/μ² and shifted by −Δm ħω_cp ([Wunner et al. 1985](https://ui.adsabs.harvard.edu/abs/1985A%26A...149..102W), Eq. 1; [Pavlov & Mészáros 1993](https://doi.org/10.1086/173274), Eq. 2.12a); at 150–400 MG it moves Hα σ− by 1.5–10.5 Å and Hβ σ− by 0.4–3.8 Å (components in 3400–8000 Å); π stationary points are unchanged. |
| `include_intrashell_lines` | `False` | The n=2 → 2 components 2p−1 → 2s0 and 2s0 → 2p+1 (σ, q = +1) and 2p0 → 2s0 (π), which exist only in a field and have no zero-field line: absolute opacity from the H2db oscillator strength f = E d/3 (about 0.18–0.20 at 300–400 MG) and the LTE share of the n=2 shell in the lower substate, thermal Doppler profile. The σ pair lies in 3400–8000 Å at about 255–660 MG (both lines at 285–610 MG; 5182 and 5546 Å at 400 MG). With Doppler profiles the absorption of each line is about an ångström wide at one field value and nearly averages out on a disk (and needs field bins far finer than the defaults; `disk_component_drift_angstrom` counts these lines when the option is on). Its magneto-optical (Faraday) wing does not: in full Stokes it shifts the continuum V/I by up to ~0.02 over hundreds of ångströms (a 450 MG dipole at 16 kK), so switching this on changes the continuum polarization, not only adds narrow lines. The motional Stark width is not included. Synthesis only, as the structure uses no magnetic lines. |
| `balmer_line_broadening` | `"zero_field_stark"` | `"motional"`: above 1 MG each Hα and Hβ component in the motional Stark table takes a one-sided exponential (mean shift s = Δα kT β²/M) convolved with the thermal Doppler profile in place of the zero-field Stark kernel (Pavlov & Mészáros 1993, Eqs. 3.27–3.31; Rosato 2023, Eq. 3). Where second order fails (most Hβ components, the Hα 3s0/3d0 pair near 280 MG) the component takes the exact F-averaged profile from diagonalising H_B + F x (infinite nuclear mass), tabulated as quantiles on a field and temperature grid, with the strength that falls in its window between neighbouring zero-field lines. Components above a Landau threshold, those whose lower level mixes with the n = 3–4 manifold (2p+1 at 315–405 MG; a single field node where the lower level mixes in a few F cells is bridged by its neighbours), and all higher Balmer lines keep the zero-field kernel. |
| `motional_scale` | `1.0` | Scales motional shifts and tabulated wavelength offsets. At `0`, components with a motional kernel use thermal Doppler profiles with their unperturbed strengths. For scales between `0` and `1`, blend the unperturbed Doppler and scaled tabulated profiles in proportion to the scale. Above `1`, keep the tabulated strengths. Used only with `"motional"`. |
| `include_paschen_brackett_lines` | `False` | The H2db components of the Paschen and Brackett lines (lower level n=3, 4, upper n′ > n), which the field moves into 3400–8000 Å (at 150–320 MG mostly the q = +1 components). Each zero-field line (Tremblay–Bergeron Stark–Doppler opacity) is shared among its components with their Δm-resolved oscillator strengths E d from H2db and the LTE share of the lower substate among the n² substates of its shell, scaled by the local shell population as the Balmer lines are; unlike the Balmer route, lines are not renormalized to their zero-field strength. Reads `h2db_paschen_brackett_subset.npz` (β ≤ 0.25; transitions whose f reaches 10⁻³ inside 3400–8000 Å). The common table limit is about 1175 MG, or 1174 MG with `include_finite_nuclear_mass=True` because the position correction increases the lookup field. Widths are the zero-field Stark–Doppler profiles of the parent lines (no motional Stark broadening); same-shell n → n lines are not included. Synthesis only. |
| `include_lyman_lines` | `False` | The Lyman components 1s0 → n = 2, 3, 4 in a field, in the synthesis and in a relaxed structure. Energies are H2db stationary-state tracks (spin-down); the dipole strengths are computed by `tools/build_lyman_table.py` (infinite nuclear mass; energies agree with H2db within 1e-4 up to 650 MG and 8e-4 at 1000 MG for components with f > 10⁻³, Thomas–Reiche–Kuhn sums within 1e-8). Each component adds its Δm-resolved oscillator strength times the zero-field Stark–Doppler line opacity of its parent line, moved to its frequency. That kernel contains the linear Stark effect of the l-degenerate atom, so its wings are probably too broad where the field lifts the degeneracy. Quasi-molecular satellites and the neutral Lyman α wing are left out: their form in a field is unknown. Requires fields above 1 MG (`ValueError` otherwise). |
| `relaxed_structure_field_megagauss` | `None` | Relax the temperature structure with the magnetic opacities of a uniform field of this strength (MG) and unknown direction instead of taking the nonmagnetic DA structure: magnetic EOS and RWA photoionization as switched on, isotropic mean of the Balmer components, Thomson scattering and the cyclotron resonance if `include_cyclotron_absorption=True`, Lyman components if `include_lyman_lines=True`. The Rosseland depth uses the same continuum. Transfer in the structure is unpolarized. Paschen, Brackett and n = 2 → 2 lines, the finite-mass positions and the motional kernel enter the synthesis only. At B → 0 its temperature at fixed column mass m is that of the nonmagnetic structure within 0.05 % for m > 2×10⁻⁵ g cm⁻² (τ_R ≳ 10⁻³) and 0.2 % for m > 5×10⁻⁸; above that the top layers are up to 8 % cooler (17 kK, log g 8.92). That remainder is the change of Balmer profile set, not the field: the relaxed structure uses the Kurucz–Griem kernels of the magnetic synthesis; with the nonmagnetic structure's Balmer lines kept, the difference vanishes. Part of a cooler top at high field may have the same origin. Because the structure is relaxed with unpolarized transfer, the emergent flux of a polarized synthesis on it need not equal σTeff⁴ exactly; check it where the flux level matters. One structure serves every surface cell of the call; a star with a wide field spread needs one call per field interval with `surface_cells`. |
| `include_cyclotron_absorption` | `False` | Replaces the zero-field free–free and Thomson terms with the cold magneto-ionic response, including cyclotron absorption, scattering and dispersion. Applies during synthesis on the nonmagnetic DA structure; with `relaxed_structure_field_megagauss` also in the structure. |
| `include_cyclotron_electron_motion` | `False` | Gives the cyclotron resonance the polarization absorbed by electrons that move along the field ([Pavlov, Mitrofanov & Shibanov 1980](https://doi.org/10.1007/BF00642367), Eqs. 3–5, first order in v/c). Without it, every electron absorbs the polarization of an electron at rest, and the more transparent of the two wave modes is too transparent in the resonance: by a factor ((1 + 2cos²θ)/cos²θ)² at the line centre where collisions are rare, 11 at θ = 29° and 36 at 60° between ray and field. Acts through the polarization, so it needs `polarized_transfer="full-stokes-iquv"` to change a spectrum: scalar transfer sees only the total opacity, which moves by less than 1 %. Needs `include_cyclotron_absorption=True`. |

### Cyclotron synthesis

The co-rotating circular component has a Doppler-broadened resonance at
λ_c = 2πm_e c²/(eB), about 10,710 Å × (100 MG / B). For example, a 300 MG
field puts the core near 3570 Å, below the default grid's 3600 Å start. Pass
an explicit wavelength grid such as `np.arange(3500.0, 3700.01, 0.25)` to
`run_model` to sample that core. Check wavelength convergence for the
fields, ray angles and instrumental resolution used in a fit.

For a built-in dipole, set `disk_field_bins=None` and leave
`disk_component_drift_angstrom=None`. Both compression modes can shift
cyclotron features by replacing a range of fields with a representative
value. For custom surface maps, check convergence with surface resolution.

The wing collision rate uses the zero-field free–free opacity. Even with
full-Stokes transfer, cyclotron scattering uses the scalar mean intensity
at each wavelength, projected into the outgoing polarization. This
approximation omits the angular and polarization dependence of the incoming
radiation and frequency redistribution. Treat inferred resonance-core
amplitudes and polarizations as exploratory.

With `include_cyclotron_electron_motion=True` the two wave modes agree with
the hot-plasma dielectric tensor within 2 % up to two Doppler widths from the
line centre, for rays at 15–82° to the field. Rays within a fraction of a
degree of perpendicular are not covered: there the relativistic mass matters.
The mean intensity in the scattering source still uses electrons at rest;
their angle-averaged opacity differs by less than 1 %.

`paper_dah_config(**parameters)` returns a `DAHConfig` with the zero-field
EOS and H I bound–free opacity at all fields (`include_rwa_photoionization`,
`include_magnetic_eos` and `include_centered_motion` all `False`). It
accepts stellar, geometry, transfer and numerical inputs and refuses
changes to these physics switches. `DAH_PAPER_PRESCRIPTION` lists them.

## Polarized output

Set `polarized_transfer="full-stokes-iquv"` and `return_stokes=True`. A
dipole also needs `disk_field_bins=None`.

```python
from wd_spectra import DAHConfig, run_model

config = DAHConfig(
    effective_temperature=15_000, logg=8.0, magnetic_field_megagauss=0.5,
    field_geometry="dipole", dipole_inclination_deg=60, disk_field_bins=None,
    polarized_transfer="full-stokes-iquv", return_stokes=True,
    sky_position_angle_deg=30,
)
run = run_model(config, "results/dah-stokes", require_convergence=True)
s = run.spectrum  # StokesSpectrum
i, q, u, v = (s.surface_flux_lambda, s.surface_flux_q_lambda,
              s.surface_flux_u_lambda, s.surface_flux_v_lambda)
```

- All four arrays are disk-integrated surface fluxes. Form Q/I, U/I and V/I
  from these sums. `run_model` also saves `stokes.txt`.
- The output uses the optical convention of
  [Landi Degl'Innocenti, Bagnulo & Fossati (2007)](https://arxiv.org/abs/astro-ph/0610262).
  For the IAU convention with the same sky axes, use `v_iau = -v`.
- `sky_position_angle_deg` rotates the field map counterclockwise from the
  sky x-axis. Rotation phases and Doppler shifts are not modeled.
- `wd_spectra.validation.magnetic_da.score_dah_circular_polarization`
  compares an observed V/I with a returned spectrum.
- Q, U and V are not validated against polarimetry. The metadata records
  `polarimetry_validated=False`.

### Custom surface maps

Pass `surface_cells=` to `compute_dah` to use your own field map (for
example a multipole at one rotation phase). Build it with
`wd_spectra.magnetic.SurfaceCells`, or with `dipole_surface_cells` and
`uniform_field_surface_cells`. The map replaces the built-in geometry. Its
maximum field selects the atomic data, and its mean field controls
convection. Temperature, gravity, quality and physics options still come
from `DAHConfig`.

## Limitations

- Accuracy degrades above about 100 MG. At high fields, stationary
  components dominate, and their shapes need a joint Stark–Zeeman treatment
  that the per-component Kurucz/Griem profiles do not provide.
- The RWA bound–free opacity is tested against quantum cross sections only
  up to about 200 MG. Above 200 MG of visible field, the continuum is
  uncertain; the metadata records a `domain_notes` entry.
- By default the atmosphere structure is nonmagnetic and the synthesis omits
  magnetic Lyman lines; `relaxed_structure_field_megagauss` and
  `include_lyman_lines` are the opt-in alternatives. H13 and higher above
  1 MG and strong-field molecules are always omitted. The opt-in
  Paschen and Brackett synthesis covers only the window-selected components
  and uses zero-field line widths.
- The Balmer motional table samples the field at 5 MG intervals. When
  adjacent samples use different kernels, their opacity and dispersion
  are blended at the local component frequency. At the table boundaries the
  endpoint kernels taper onto the Stark fallback over one field interval.
  This interpolation keeps the transition continuous. Accuracy between
  samples remains limited where profiles change rapidly with field. Older
  external Hα-only tables are still supported with their second-order kernels.
- The accepted range (5000–40,000 K, log g 7–9.5) is wider than the tested
  sample.

See also the general [limitations](../limitations.md). Data attribution is in
the [third-party notices](../../THIRD_PARTY_NOTICES.md).

## Tested range

See [tested points](../tested-temperature-ranges.md).
