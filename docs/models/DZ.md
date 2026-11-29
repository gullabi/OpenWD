# Metal-polluted atmospheres: DZ, DBZ and DAZ

[Model guide](README.md) · [Getting started](../getting-started.md) ·
[Observational comparisons](../validation/dz-observational-comparisons.md)

OpenWD computes LTE atmospheres of white dwarfs with metals in a helium or
hydrogen host. You give the effective temperature (Teff), the surface gravity
(log g) and the abundances. OpenWD solves a new atmosphere and returns the
emergent surface spectrum. It does not fit observations.

| | `DZConfig` (DZ, DBZ) | `DAZConfig` (DAZ) |
| --- | --- | --- |
| Host | Helium, with optional trace hydrogen | Hydrogen |
| Abundances | log10 N(Z)/N(He); trace H as `log_hydrogen_abundance` = log10 N(H)/N(He) | log10 N(Z)/N(H) |
| Convection | ML2, alpha = 1.25 | ML2, alpha = 0.7 |
| Default mixture | GD 40 | G29-38 |
| In-memory function | `compute_dz` | `compute_daz` |

The metals can be any of C, N, O, F, Ne, Na, Mg, Al, Si, P, S, Ar, Ca, Sc, Ti,
V, Cr, Mn, Fe, Co, Ni, Cu and Zn. All required data are bundled; see
[Getting started](../getting-started.md) for the installation.

## Run a model

```python
from wd_spectra import DAZConfig, DZConfig, run_model

# Helium host (DBZ): GD 40
dz = run_model(
    DZConfig(
        effective_temperature=15_300, logg=8.0,
        log_hydrogen_abundance=-6.16,          # log10 N(H)/N(He)
        abundances={"C": -7.2, "O": -5.61, "Mg": -6.24, "Si": -6.76, "Ca": -6.88,
                    "Ti": -8.61, "Cr": -8.31, "Mn": -8.62, "Fe": -6.48},  # log10 N(Z)/N(He)
        quality="standard",
    ),
    "results/dz-gd40",
    require_convergence=True,
)

# Hydrogen host (DAZ): G29-38
daz = run_model(
    DAZConfig(
        effective_temperature=11_820, logg=8.40,
        abundances={"C": -6.90, "O": -5.00, "Mg": -5.77, "Si": -5.60, "Ca": -6.58,
                    "Ti": -7.90, "Cr": -7.51, "Fe": -5.90},  # log10 N(Z)/N(H)
        quality="standard",
    ),
    "results/daz-g29-38",
    require_convergence=True,
)

spectrum = dz.spectrum  # vacuum wavelength (Å), surface F_lambda, line-free continuum
print(dz.convergence_verified, daz.convergence_verified)
```

Each call is a cold start and needs a new output directory. A standard DAZ run
takes minutes on one core. A line-rich DZ can take up to a few hours. The
abundance dictionary replaces the whole default mixture. With
`require_convergence=True`, an uncertified atmosphere raises an error.

The scripts `examples/one_shot_dz.py` and `examples/one_shot_daz.py` do the
same from the command line (`--help` lists the flags).

## Options

| Option | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `effective_temperature`, `logg` | both | DZ 15300 K, 8.0; DAZ 11820 K, 8.40 | Stellar parameters. |
| `abundances` | both | GD 40 (DZ), G29-38 (DAZ) | Log number ratios to the host. |
| `log_hydrogen_abundance` | DZ | -6.16 | log10 N(H)/N(He). Use `None` for no hydrogen. |
| `quality` | both | `"standard"` | `"quick"` (20 depths, interface test only), `"standard"` (40), `"production"` (80). |
| `maximum_metal_charge` | both | 3 | Highest ion charge of each metal. |
| `formal_maximum_metal_lines` | both | `None` (20,000; 1000 for `quick`) | Line budget of the spectrum. The structure uses the same list. |
| `strong_line_atomic_data` | both | `"nist-asd"` | Replaces matched transitions (NIST grade C or better, f ≥ 10⁻⁴) with NIST ASD values, for the neutral and singly ionized ions of C, N, O, Na, Mg, Al, Si, P, S, Ca, Ti, Cr, Mn, Fe and Ni at 1150–9000 Å. `"stout"` keeps the Stout values (the default before 2026-11-02). |
| `ca_ii_resonance_source` | both | `"chianti-reduced"` | Ca II H and K source function. `"lte"` uses LTE. |
| `ca_ii_crd_frequency_dependent_source` | both | `True` | With `"chianti-reduced"`, scales the line-centre source function by B_ν(ν)/B_ν(ν₀) across the H and K profiles, so the far wings follow Kirchhoff's law. `False` uses one source value per depth at every frequency (the behaviour before 2026-11-18). |
| `helium_hydride_ion` | DZ | `True` | Adds H⁺ + He ⇌ HeH⁺ to the trace-hydrogen ionization (D₀ of Pachucki & Komasa 2012; partition function from ExoMol ADJSAAM). It raises the electron density of cool, metal-poor DZA atmospheres and has no effect without hydrogen. `False` reproduces models before 2026-11-18. |
| `lyman_profile_source` | both | DZ `"stark"`, DAZ `"allard"` | Lyman-line profiles. |
| `metal_neutral_h_broadening` | DAZ | `"barklem"` | Neutral-H widths of metal lines. `"unsold"` uses Unsöld widths only. |
| `h2_lyman_werner_lines` | DAZ | `False` | Adds H₂ Lyman and Werner lines to the final spectrum. |

The remaining fields are numerical controls. Keep their defaults.

## Physics

### Metal physics (both hosts)

- **Charge and opacity.** All ions share one electron density. Metal
  electrons, bound–free opacity and lines enter the atmosphere structure,
  not only the final spectrum.
- **Trace approximation.** Metals are left out of the pressure, mass density
  and thermodynamic derivatives. These come from the host EOS. Metal-rich
  mixtures need the [D6 module](D6.md).
- **Atomic data.** Levels and transitions come from the Atomic Line List v3
  (van Hoof et al. 2018) in Stout format. Selected Kurucz (2011) transitions
  are added; see the [atomic-data notes](../../src/wd_spectra/data/atomic/README.md)
  and the [Kurucz selection check](../validation/independent-kurucz.md).
  Matched transitions of the neutral and singly ionized ions of the same
  15 elements take evaluated NIST ASD oscillator strengths
  (`strong_line_atomic_data`, see [Sr and NIST lines](../development/strontium.md)).
  Sr and Nb are not in Stout; their levels and transition probabilities
  come from NIST ASD (see [Sr lines](../development/strontium.md)).
  Ionization energies come from NIST ASD.
- **Continuum.** Helium hosts use level-resolved Opacity Project cross
  sections for C I–II, O I–II, Mg I–II, Al II, Si I–II, S II and Fe II.
  Other ions, and all ions in hydrogen hosts, use Verner et al. (1996) fits.
- **Lines.** The spectrum includes electric-dipole lines with f ≥ 1e-4, up to
  20,000 lines. The structure includes the same lines, opacity-sampled at
  R = 1000. Profiles are Voigt functions. The widths come from:
  - radiative damping (Kurucz 2011, or the summed level decay rates);
  - electron impact (measured or semiclassical widths for strong Na I, Mg I,
    Mg II and Ca II lines; Kurucz Stark constants; otherwise the SYNSPEC
    n_eff⁵ scaling);
  - neutral perturbers (Unsöld 1955; Barklem et al. 2000 for H where tabulated).
- **Ca II H and K.** The final spectrum uses a non-LTE line source function
  in complete redistribution. A photon can be re-emitted in the same line,
  move collisionally to the other 4p level, or be destroyed by electron
  collisions (CHIANTI rates; Del Zanna et al. 2021) or by branching into the
  infrared triplet. The populations stay LTE. The line emission at each
  frequency is the line-centre source function times B_ν(ν)/B_ν(ν₀), so the
  He-broadened far wings follow Kirchhoff's law (since 2026-11-18; before,
  one source value was used at every frequency, which made the wings about
  2× too bright 400 Å blueward and 2× too dark 550 Å redward at 4000 K).

### Helium hosts (DZ, DBZ)

- **Equation of state.** Hummer–Mihalas helium supplies the ionization and the
  ideal pressure. The He-REOS.3 table (Becker et al. 2014) adds only its
  non-ideal excess, the interaction of neutral helium: the excess Gibbs
  potential relative to Hummer–Mihalas, from the table's densities on the
  neutral isotherms (T ≤ 20,000 K). Density, c_P, Q and ∇_ad come from that one
  potential (C3), so they are consistent and have no kinks at the isotherms.
  The excess fades as helium ionizes (with the HM neutral fraction squared
  above 20,000 K) and in the dilute gas. Before 2026-11-29 the table itself
  supplied density, energy and their derivatives everywhere, which made ∇_ad
  nearly constant between the 10, 20 and 30 kK isotherms and wrong in the He I
  ionization zone. The first ionization potentials of C, Na, Mg, Ca and Fe are
  lowered with the dense-helium fit of Blouin et al. (2018).
- **He⁻ free–free.** The dilute coefficient is reduced for a dense fluid
  (Iglesias et al. 2002). The helium structure factor uses the Rogers–Young
  closure (Rogers & Young 1984) with the Ross & Young (1986) potential.
- **Unified line profiles.** Ca II H&K, Mg II h&k, Mg I b and Na I D use
  unified He profiles computed for OpenWD (paper appendix), for 3000–12000 K and
  n(He) = 1e19–1e23 cm⁻³. Mg I 2852 Å and Ca I 4227 Å use the profiles of
  Allard et al. (2018) and Blouin et al. (2019). Si II 1260–1265 Å uses a
  unified Si⁺–He profile. At n(He) ≥ 1e20 cm⁻³, a table replaces the Voigt
  profile. At lower density, OpenWD uses the larger of the two.
- **Level populations.** Hummer–Mihalas occupation probabilities include
  the charged microfield. The neutral-He excluded volume applies only to
  Rydberg levels (larger than the n* = 4 orbital).
- **Trace hydrogen.** Hydrogen and helium lines follow the
  [DAB](DAB.md) and [DB](DB.md) policies. The trace-hydrogen ionization
  includes H⁺ + He ⇌ HeH⁺ (since 2026-11-18): with D₀ = 14 874.213 cm⁻¹
  (Pachucki & Komasa 2012) and the ExoMol ADJSAAM partition function,
  K = n(HeH⁺)/[n(H⁺) n(He)] = 1.9e-22 cm³ at 6000 K. Where He is dense and
  hydrogen supplies part of the electrons (cool, metal-poor DZA), the
  electron density rises by up to ~80% (vMa2, τ_R ≈ 2). In the structure, every
  trace-H line whose line-centre optical depth above τ_R ≈ 1 is at least
  10⁻³ has its Doppler core resolved (logarithmic offsets from a tenth of the
  Doppler width at the coolest layer to ±5 Å). Five points per line had
  weighted Lyα up to ten times its area. In PG 1225-079 (10,800 K, log H/He =
  −4.05) this resolves 58 lines, moves the Lyα core by 0.5% and the Ca II H/K
  cores by 0.2%, and the model converges faster (1.6 → 1.3 h).
- **Cold start.** Below Rosseland depth one the gray seed is replaced by the
  Schwarzschild-limited (adiabatic) structure of the same EOS, down to the
  material's own Rosseland depth 100. The gray law would heat those layers
  until He⁻ free–free and He bound–free opacity end the seed barely below
  the photosphere. Helium convection is so efficient that the superadiabatic
  excess carrying the flux is below the temperature tolerance; at such
  interfaces the solver imposes the equivalent local ML2-gradient equation,
  as for cool DAs. Certification still uses the actual total flux. Together
  these make cool, metal-poor DZs (8000–9000 K, log Ca/He = −12) converge
  from a cold start; before 2026-11-28 they stalled.

### Hydrogen hosts (DAZ)

- The host uses the [DA](DA.md) equation of state, with H₂, H₂⁺, H⁻ and H₃⁺
  in cool atmospheres, and the DA hydrogen line policy.
- Neutral-H widths of metal lines come from Barklem et al. (2000) where
  tabulated, and from Unsöld (1955) otherwise.
- `h2_lyman_werner_lines=True` adds photospheric H₂ Lyman and Werner lines
  (Kurucz `h2bx`/`h2cx`) with fluorescent source functions. See the
  [DA guide](DA.md).
- Dense-helium physics does not apply to hydrogen hosts.

## Validation

All comparisons use published Teff, log g and abundances. Nothing is refit.
The [observational comparisons](../validation/dz-observational-comparisons.md)
give the sources, data processing and further stars.

### Seven polluted white dwarfs

[![Observed optical spectra of seven metal-polluted white dwarfs compared with OpenWD models](../assets/dz-daz-paper.png)](../assets/dz-daz-paper.pdf)

Optical spectra (gray) and OpenWD models (orange) of G149-28, PG 1225-079,
SDSS J0738+1835, Ton 345, GALEX J1931+0117, WD J1013+0259 and WD J0259-0721.
Parameters come from Zuckerman et al. (2011), Klein et al. (2011), Dufour et
al. (2012), Wilson et al. (2015), Vennes et al. (2011) and Izquierdo et al.
(2023). The models reproduce most metal features. Ca II H and K in PG 1225-079
are weaker in the model than in the data.

### Far ultraviolet

[![HST/COS G130M spectra of six polluted white dwarfs compared with OpenWD models](../assets/uv-paper.png)](../assets/uv-paper.pdf)

HST/COS G130M spectra (gray) and OpenWD models (orange) of G29-38,
WD 1425+540, GD 40, G241-6, GD 378 and GD 61. Parameters come from Xu et al.
(2014, 2017), Jura et al. (2012), Klein et al. (2021) and Farihi et al. (2013).
The G29-38 model includes H₂ lines (green ticks). Agreement is good in both
windows. Outside them, the Si II 1260–1265 Å wings of GD 40 and G241-6 are
weaker in the model than in the data.

### Cool DZs

[![Observed optical spectra of six cool polluted white dwarfs compared with OpenWD models](../assets/dz-cool-paper.png)](../assets/dz-cool-paper.pdf)

Optical spectra (gray) and OpenWD models (orange) of five cool helium-host DZs
and the cool DAZ WD J1336-0337. Parameters come from Hollands et al. (2017),
O'Brien et al. (2026), Izquierdo et al. (2026), Blouin et al. (2019),
Coutu et al. (2019), Swan et al. (2023) and Kilic et al. (2026). The models
reproduce the overall spectral shapes and most line strengths. The wings of
the strongest lines in the coolest, most metal-rich stars do not match in detail.

## Fit an observed spectrum

The [DZ fitting example](../examples/fitting-dz.md) fits Ca, Mg and Fe in a
UVES spectrum of PG 1225-079 on one fixed atmosphere structure.

## Limitations

- Metals are trace species in the EOS. Use [D6](D6.md) for metal-dominated
  mixtures.
- Populations are LTE. Only Ca II H and K have a non-LTE source function.
- Unified He profiles exist only for the lines listed above. Other lines in
  dense helium use impact widths.
- The atmospheres are plane parallel and chemically homogeneous.

See [limitations](../limitations.md) for the shared caveats.

## Tested range

See [tested points](../tested-temperature-ranges.md).
