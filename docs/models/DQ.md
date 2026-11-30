# DQ: helium atmospheres with carbon

[Model guide](README.md) · [Getting started](../getting-started.md)

> **Status: in development, not yet ready for broader use.** DQ models
> converge from cold starts and pass all atmosphere checks. Their spectra
> match SDSS well only above about 7000 K. Below that the Swan bands are too
> deep, and peculiar DQs are not reproduced (see [Validation](#validation)).
> Do not use them to fit stellar parameters or carbon abundances yet.

`DQConfig` computes hydrogen-free, nonmagnetic, helium-dominated LTE
atmospheres with trace carbon and C₂. The transfer is refractive in both the
structure and the final spectrum. Each request is a cold start from a gray
seed. OpenWD does not fit observations.

All DQ data are bundled; see [Getting started](../getting-started.md) for the
installation.

## Run a model

```python
from wd_spectra import DQConfig, run_model

run = run_model(
    DQConfig(
        effective_temperature=9347,
        logg=8.041,
        log_carbon_to_helium=-4.107,  # log10 N(C)/N(He)
    ),
    "results/dq-9347",                # must be a new directory
    require_convergence=True,
)
spectrum = run.spectrum  # vacuum wavelength (Å), surface F_lambda
```

A DQ run can take several hours and several GiB of memory. It runs in an
isolated worker with one numerical thread. Progress is printed and written to
`worker/progress.json` in the output directory. Run one object at a time.

`compute_dq(config, output_directory=...)` returns the result in memory. Its
optional `wavelength` array changes only the output grid.

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `effective_temperature` | 8000 K | Teff. |
| `logg` | 8.0 | log10 of the surface gravity (cgs). |
| `log_carbon_to_helium` | -5.0 | log10 N(C)/N(He). Allowed range: -12 to -3. |
| `quality` | `"standard"` | The only accepted value. |
| `maximum_seconds` | 28800 | Wall-clock budget. The run raises an error when it is used up. |
| `include_c2_ca` | `True` | C₂ C–A band opacity. `False` is a diagnostic omission. |

## Physics

- **Equation of state.** The helium fluid uses the He-REOS.3 table
  (Becker et al. 2014). Only its departure from the ideal monatomic gas,
  ln(ρ/ρ_ideal) and u − 3kT/2m, is interpolated: PCHIP in log P and a monotone
  C¹ Hermite in log T. c_P, Q and ∇ad are analytic derivatives of the same
  interpolant, so ∇ad is continuous at the table isotherms (linear
  interpolation in log T gives jumps of up to 40% there). He, C and C₂ are in
  coupled chemical equilibrium.
- **Continuum.** The He⁻ free–free opacity follows John (1994) above
  5063 Å. Blueward, as in DZ, a first-principles e–He partial-wave shape is
  scaled to John's edge value, so the opacity is continuous at the edge. The
  opacity includes the dense-helium correction of Iglesias et al. (2002). The fluid structure factor comes from
  a Rogers–Young closure (checked against Monte Carlo), and the table extends
  to 2.91 g cm⁻³. The 1/|ε|² factor of Blouin et al. (2018) is not applied,
  because the refractive transfer already supplies the 1/n propagation factor
  ([record](../development/history/dq-dense-he-ff-2026-10-15.md)).
- **Carbon line wings.** At n_He ≈ 10²²–10²³ cm⁻³, unbounded far red Lorentz
  wings of the UV C I lines would dominate the optical continuum of cool DQs.
  The C*–He upper states are repulsive (Allard & Spiegelman 2024), so the red
  wing is bounded by the ground-state Boltzmann factor exp(−h|Δν|/kT). Blue wings
  and line cores are unchanged. Unified C–He profiles would replace this bound.
- **C₂ Swan bands.** The Hornkohl/Parigger line list (Parigger et al. 2015) is
  scaled to the band strength of Brooke et al. (2013). ExoMol 8states
  (Yurchenko et al. 2018; McKemmish et al. 2020) fills the levels outside its
  coverage. The density shift of the bands follows Blouin et al. (2019)
  (0.2ρ eV, integrated over each depth cell). NEVPT2 C₂–He calculations
  give the same mean shift. Lines otherwise have thermal Doppler profiles;
  there is no He collisional broadening of the Swan lines.
- **Other C₂ systems.** ExoMol 8states gives the other systems and the
  partition function. The Deslandres–d'Azambuja (C–A) system uses band
  envelopes from the Einstein coefficients of Lino da Silva (2024).
- **Atomic carbon.** C I–IV lines come from the Atomic Line List v3
  (van Hoof et al. 2018).
- **Transfer.** Refractive radiative transfer includes bent and trapped
  rays, scattering and a screened lower boundary. The method follows
  Blouin et al. but is not an exact copy.
- **Solver.** DQ supplies only physics to the shared structure solver,
  which runs unmodified, as for cool DBs. When boundary screening fails, the
  bottom pressure rises fourfold and the solve repeats. See the
  [October 2026 audit record](../development/history/dq-shared-solver-2026-10-14.md).
- **Sampling.** The structure uses every fourth wavelength node of the
  combined line and continuum grid. The final spectrum uses the full grid.
- **Acceptance.** A run must pass the five atmosphere checks. It must then
  pass an independent bolometric check on 218,520 wavelength points:
  |F_bol/(σ Teff⁴) − 1| ≤ 0.002. No flux is rescaled. A failed check raises
  an error.

## Validation

Six DQs from Koester & Kepler (2019), 5953–9347 K, with SDSS DR17 spectra,
were run from cold starts with the release code. Each uses the published
Teff, log g and C/He. The flux scale is (R/d)², from the published mass and
the Gaia parallax. Nothing is fitted. All six models converge and pass the
five atmosphere checks and the bolometric check. In the figure the release
model is orange; the blue curve uses the Carbon et al. (1969) He⁻ free–free
fit below 5063 Å, which DQ does not use.

[![Six DQs from this release against SDSS](../assets/dq-release-validation.png)](../assets/dq-release-validation.png)

| Star | Teff | Shape RMS | Band-depth RMS |
| --- | ---: | ---: | ---: |
| J1235+3918 | 9347 K | 0.093 | 0.023 |
| J0916+1011 | 8451 K | 0.091 | 0.014 |
| J0940+0210 | 7256 K | 0.064 | 0.036 |
| J0929+3310 | 6659 K | 0.165 | 0.178 |
| J1225+4706 | 6294 K | 0.132 | 0.158 |
| J1201+3400 | 5953 K | 0.365 | 0.324 |

Here, shape is the RMS over 4200–5720 Å after both spectra are normalized at
6320–6500 Å. Band depth is the RMS of ln(model/data) about a linear trend over
the same range. Above about 7000 K the band depths agree to a few percent.
Below that the Swan bands are too deep, and the 6300–6700 K stars are also
10–18% too bright at 3900–4300 Å. A larger 23-star comparison, made with the
Carbon et al. (1969) fit and with an empirical Swan-line cut that is not part
of OpenWD, is in the
[DQ guide at commit e631345](https://github.com/kareemelbadry/OpenWD/blob/e631345a780a773fee9e35ef3be19f30f9c7b96c/docs/models/DQ.md#validation).

Peculiar DQs (J0804, J1803; Teff < 6000 K, ρ ≈ 0.4–1 g cm⁻³) are not
reproduced. Their modeled Swan bands are about twice too deep, and the
band shapes and positions differ from the observed ones. Tested and rejected:

- full Voigt, Lorentz or ab initio quasi-static Swan profiles;
- the Blouin et al. recipe;
- turning off refraction or the dense He⁻ ff correction;
- He–He–He collision-induced absorption;
- fitting C/He (as a diagnostic).

A real fix needs C₂–He line shapes at fluid densities.

## Limitations

- Only trace-carbon, hydrogen-free, nonmagnetic DQs are in scope. Hot
  carbon-dominated DQs, hydrogen-bearing DQs and DQp stars are not.
- The dense-mixture EOS, the molecular collision profiles and the gray
  refractive ML2 coupling are approximations.
- Below about 7000 K the Swan bands are too deep; by 6000 K (photospheric
  ρ ≳ 0.2 g cm⁻³) they are far too deep. Peculiar DQs are not reproduced.
- The C–A system is a band-envelope approximation, not a resolved line list.
- The bolometric check fixes the integrated flux, not its wavelength
  distribution. The stride-four structure sampling is not a 1% spectral bound.

See [limitations](../limitations.md) for the shared caveats.

## Tested range

See [tested points](../tested-temperature-ranges.md).

## Regression tests

The fast test suite covers the chemistry, transfer and controller. The fixed
spectrum check, `python tools/validate.py spectra --case dq-j1311`, recomputes
the J1311 spectrum on a stored atmosphere. The cold canary solves J1235 from scratch:

```sh
python tools/validate.py cold --case dq-j1235 --jobs 1 --timeout 28800 --output results/dq-cold-check
```

The [transfer-kernel record](../development/history/dq-ca-default-2026-09-17.md)
describes the bitwise tests of the DQ transfer kernels.
