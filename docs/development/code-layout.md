# Code layout

[Documentation home](../README.md) · [Contributor guide](README.md)

This page says where each part of OpenWD lives. Every module has a docstring
that describes it in more detail.

## How a model run flows through the code

1. `run_model` (`models/automatic.py`) validates the configuration and calls
   `select_physics` (`models/selection.py`). The selection is saved in
   `model-run.json` before the solve starts and never changes afterwards.
2. The selected preset (a `compute_*` function in `models/`) builds the
   equation of state, the opacities and a cold seed atmosphere.
3. The shared trust-region Newton solver (`adaptive_structure.py` for LTE
   models, `nonlinear.py` for the general driver) iterates the structure until
   the convergence checks in `_convergence.py` pass.
4. `spectrum.py` (or the family's own synthesis) computes the emergent
   spectrum on the converged structure, and `models/common.py` saves the
   result.

Two workflows run in a child process: the dense-helium DB worker
(`_cool/run_cool_db.py`) and the DQ worker (`_dq/worker.py`).

## `src/wd_spectra/`

### Public interface: `models/`

| Module | Contents |
| --- | --- |
| `automatic.py` | `run_model`: physics selection, the run record and the worker processes. |
| `selection.py` | `select_physics` and the saved `PhysicsSelection`. |
| `common.py` | `ModelData` (bundled data paths), `ModelResult`, quality presets, saving and loading results. |
| `stellar.py` | `DAConfig`, `DBConfig`, `DABConfig`, `DZConfig` and their `compute_*` functions. |
| `daz.py`, `dq.py`, `hot.py`, `pg1159.py`, `d6.py`, `warm_dq.py`, `dah.py`, `sdb.py` | One module per remaining class: its configuration and `compute_*`. |
| `cli.py` | Command line used by `examples/one_shot_*.py`. |

`wd_spectra/__init__.py` re-exports the configurations, `run_model`, the
result types and a few low-level functions.

### Structure solver and transfer

| Module | Contents |
| --- | --- |
| `atmosphere.py` | The `Atmosphere` structure, gray and continuum seeds, and the radiative-equilibrium builders for H, He, H/He and metal mixtures. |
| `adaptive_structure.py` | The LTE structure solver: phases, local energy balance, flux checks. |
| `nonlinear.py` | Safeguarded trust-region Newton driver shared by all families. |
| `_convergence.py` | The convergence certificate (flux, local energy, temperature correction, source closure, lower boundary). |
| `_domain.py` | Deepening of the lower boundary inside one solve. |
| `_thermal_conditioning.py`, `_thermal_branches.py` | Local thermal conditioning of the cold start and restarts on the other thermal branch of thin layers. |
| `convection.py`, `_ml2_auxiliary.py`, `_ml2_onset_proposal.py` | ML2 mixing-length convection and the Newton proposals at the convective onset. |
| `_energy_balance.py`, `_rosseland.py`, `_material_response.py` | Cell energy balance, Rosseland means, finite-difference stencils. |
| `radiative_transfer.py` | Formal solution with Python and C backends, including polarized transfer. |
| `_stable_feautrier.py`, `_mass_feautrier.py`, `_monotone_formal.py`, `_linear_scattering.py`, `_spectrum_source.py` | Feautrier transfer on optical-depth and column-mass cells, and the formal solution of the final spectrum. |
| `spectrum.py` | Spectrum synthesis on a converged LTE structure. |

### Equation of state and opacity

| Module | Contents |
| --- | --- |
| `eos.py` | Hummer–Mihalas LTE equations of state for H, He and H/He. |
| `dense_eos.py`, `dense_helium_continuum.py` | He-REOS.3 table and dense-fluid corrections of the helium continuum. |
| `molecules.py`, `_mixed_molecules.py`, `_mixed_cia.py`, `h2_lines.py` | Molecular hydrogen chemistry, H/He molecular closure, H₂–He CIA, H₂ Lyman/Werner lines. |
| `opacity.py`, `stark.py`, `gaunt.py`, `quasimolecular.py`, `_hydrogenic_stark.py` | Hydrogen continuum and lines: Stark tables, Gaunt factors, Allard Lyman profiles. |
| `helium.py`, `helium_stark.py`, `helium_ii_stark.py`, `helium_impact.py`, `helium_molecular.py` | Helium continuum and lines. |
| `mixture.py` | Opacity of homogeneous H/He mixtures. |
| `metals.py`, `_kurucz_supplements.py`, `neutral_stark.py`, `cool_metal_nlte.py` | Metal populations and line opacity, the Kurucz additions, widths and the Ca II H&K source function. |
| `_faddeeva.py`, `constants.py`, `_compat.py`, `_provenance.py` | Voigt function, physical constants, NumPy compatibility, content hashes. |

### NLTE

| Module | Contents |
| --- | --- |
| `nlte_core.py`, `nlte.py`, `_nlte_radiative_integrals.py` | Shared NLTE interfaces and radiative-rate helpers. |
| `multilevel_nlte.py` | Multilevel hydrogen atom. |
| `helium_nlte.py`, `helium_i_atom.py`, `helium_collisions.py`, `chianti.py` | Coupled He I/He II/He III atom and its collision data. |
| `hot_nlte.py`, `_hot_structure.py`, `_hot_mali.py`, `_hot_rates.py`, `_hot_response.py`, `_hot_recovery.py` | DO/DAO and sdB NLTE structure: equations, MALI, rate reuse, recovery proposals. |
| `_sdb_population_continuation.py` | Line-strength continuation of the sdB population solve. |
| `pg1159.py`, `pg1159_oxygen.py`, `pg1159_presets.py`, `_pg1159_*.py` | PG 1159 He/C/O model atoms, structure equations and transfer. |
| `light_metal_nlte.py`, `hot_trace_metals.py` | Trace-metal NLTE line formation on a fixed hot atmosphere. |

### Other model families

| Module | Contents |
| --- | --- |
| `d6.py`, `warm_dq.py` | Metal-dominated LTE mixtures (D6) and carbon atmospheres with H and He (Warm DQ). |
| `magnetic.py`, `magnetic_atomic.py`, `magnetic_continuum.py`, `magnetic_eos.py`, `magnetic_metals.py`, `kurucz_griem.py` | DAH line opacity, surface geometry and polarized transfer, and Zeeman splitting of metal lines. |
| `cool_da.py` | Mean-3D temperature corrections of cool DA line profiles. |
| `carbon_molecular.py`, `c2_profiles.py`, `c2_overlap.py` | C₂ chemistry and opacity for DQ models (`c2_overlap.py` only builds the table). |
| `_dq/` | The classical DQ model. `_dq/__init__.py` lists its modules. |
| `_cool/` | The dense-helium DB worker and the molecular-DAB data check. `_cool/__init__.py` describes it. |
| `validation/` | Readers of observed and published spectra used by the comparisons. |

### Data and compiled code

- `src/wd_spectra/data/`: bundled atomic, molecular and opacity tables. Each
  directory has a README with sources and checksums; see also the
  [third-party notices](../../THIRD_PARTY_NOTICES.md).
- `csrc/`: the C extension `wd_spectra._rt` (transfer, line-profile and Stark
  kernels). See the [contributor guide](README.md#c-extension).

## Outside the package

| Directory | Contents |
| --- | --- |
| `tests/` | Unit and component tests, fixed-spectrum regressions (`spectral` marker) and cold-start canaries (`canary` marker). Fixtures are in `tests/data/`; each fixture directory has a README with its provenance. |
| `tools/` | `validate.py` (the validation tiers), CI sharding and policy, and builders of bundled tables and fixtures. |
| `scripts/` | Builders of bundled line and profile tables from published data. |
| `research/` | Scripts that reproduce the figures and validations in the model guides, and the drivers of the hot trace-metal and sdB metal models. The guide or development page that uses a script names it. |
| `benchmarks/` | Timing benchmarks; see [performance](performance.md). |
| `examples/` | One-shot scripts for each class and the example notebooks. |
| `docs/` | User and contributor documentation. `docs/development/history/` holds dated records. |
