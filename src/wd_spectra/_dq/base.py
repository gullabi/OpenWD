"""DQ material core: He/C/C2 chemistry, EOS, cold seed and the structure solve.

:class:`DQMaterial` supplies the chemistry, the He-REOS.3 equation of state,
the hydrostatic seed, the structure wavelength grid and one call into the
shared structure solver
(:func:`wd_spectra.adaptive_structure.solve_adaptive_lte_structure`), which
is used unchanged through its callbacks. Opacity, scattering and the emergent
spectrum come from the subclasses in :mod:`.opacity` and
:mod:`.refractive_material`; :mod:`.runtime` assembles the released material.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import numpy as np

from ..adaptive_structure import solve_adaptive_lte_structure
from .._rosseland import rosseland_mean_from_opacity_grid
from ..atmosphere import (
    Atmosphere,
    helium_continuum_atmosphere,
    _metal_line_opacity_sampling_grid,
)
from ..carbon_molecular import (
    carbon_helium_lte_state,
    C2_DISSOCIATION_ENERGY_EV,
    C2_DISSOCIATION_REFERENCE,
)
from ..eos import HeliumThermodynamics, hummer_mihalas_helium_lte
from ..dense_eos import read_helium_reos3_table
from ..dense_helium_continuum import DenseHeliumCorrectionTable
from ..metals import (
    read_stout_atomic_database,
    read_verner_photoionization_database,
    selected_metal_lines,
)
from ..models.stellar import _helium_tables, _metal_structure_line_budget
from .data import data_root


def _complete_stationarity(solve_step, seed, max_iterations, iteration_callback):
    """Finish an early small-*accepted*-step exit within this one calculation.

    A small damped step is not necessarily a small unrestricted correction.
    Rebuild the shared solver's Jacobian only when all interior physical gates
    pass and stationarity alone prevents certification. No stored/neighboring
    model is read, no physics changes and no tolerance is relaxed. Progress
    must strictly reduce the measured correction; the original iteration
    budget bounds all additional work. Failed attempts remain in metadata.
    """
    used, segments = 0, []
    previous = np.inf
    while True:

        def report(i, a, d):
            if iteration_callback is not None:
                iteration_callback(
                    used + i, a, {**d, "dq_stationarity_pass": len(segments)}
                )

        result = solve_step(seed, max_iterations - used, bool(segments), report)
        meta = result.metadata
        count = int(meta.get("radiative_equilibrium_iterations", 0))
        used += count
        cert = meta.get("equilibrium_certificate", {})
        segments.append(dict(iterations=count, certificate=cert))
        failures = set(cert.get("failures", []))
        check = cert.get("checks", {}).get("temperature_stationarity", {})
        correction = check.get("value")
        if (
            not failures
            or not failures <= {"temperature_stationarity", "boundary_screening"}
            or "temperature_stationarity" not in failures
            or not check.get("measured")
            or correction is None
            or not np.isfinite(correction)
            or correction >= previous
            or count < 1
            or used >= max_iterations
        ):
            break
        previous = correction
        logging.getLogger(__name__).info(
            "DQ same-calculation stationarity completion: unrestricted correction %.6g; "
            "fresh Jacobian, unchanged physics and tolerance, %d iterations remain",
            correction,
            max_iterations - used,
        )
        seed = result
    return replace(
        result,
        metadata={
            **result.metadata,
            "radiative_equilibrium_iterations": used,
            "dq_stationarity_segments": segments,
            "dq_stationarity_completion_passes": len(segments) - 1,
        },
    )


@dataclass(frozen=True)
class DQConfig:
    """Physical inputs of one classical DQ atmosphere (internal).

    :func:`wd_spectra._dq.runtime.make_material` builds it from the public
    :class:`wd_spectra.models.dq.DQConfig`, and ``run.json`` records it.
    Trace carbon in a hydrogen-free, nonmagnetic helium atmosphere; the
    carbon abundance is log10 N(C)/N(He). C2 data must be supplied; nothing is
    downloaded during spectrum generation.
    """

    effective_temperature: float = 8000.0
    logg: float = 8.0
    log_carbon_to_helium: float = -5.0
    quality: str = "standard"
    c2_table_path: str | None = None
    mixing_length_alpha: float = 1.25
    molecular_structure_resolving_power: float = 1500.0
    # Dense-helium He- free-free correction table (Iglesias et al. 2002);
    # None selects the packaged table. Its wavelength domain also bounds the
    # structure grid.
    helium_dense_continuum_path: str | None = None


class DQMaterial:
    """Chemistry, EOS, seed and structure-solve driver of the DQ material.

    Subclasses supply ``absorption(current, wavelength)``,
    ``scattering(current, wavelength)`` and ``spectrum(...)``.
    """

    _ATOMIC_WAVELENGTH_BOUNDS_ANGSTROM = (100.0, 100_000.0)
    seed_tau_min = 1.0e-12
    _ATOMIC_MINIMUM_OSCILLATOR_STRENGTH = 1.0e-4

    def __init__(self, config, data, table):
        self.config, self.table = config, table
        self.dense_continuum = DenseHeliumCorrectionTable(
            config.helium_dense_continuum_path or data_root() / "correction.npz"
        )
        # Ideal-excess interpolation: the same He-REOS.3 data, but with the
        # exact ideal-gas limit and continuous c_P, Q and nabla_ad between the
        # 1.7-2x spaced table isotherms (see HeliumREOS3Table).
        self.helium_reos3 = read_helium_reos3_table(
            data.helium_reos3
        ).with_interpolation("ideal-excess")
        self.atomic = read_stout_atomic_database(
            data.stout, elements=("C",), maximum_charge=3
        )
        self.photo = read_verner_photoionization_database(
            data.verner_photoionization, elements=("C",), maximum_charge=3
        )
        self.he_i, self.he_ii = _helium_tables(data)
        self.cached = None
        # Carbon lines that refine the structure wavelength grid, selected
        # once from a fixed physical wavelength domain; the requested output
        # interval never changes them.
        self.structure_grid_lines = None
        self.structure_grid_line_policy = None

    def chemistry(self, current):
        if self.cached is not None and self.cached[0] is current:
            return self.cached
        answer = carbon_helium_lte_state(
            current,
            self.atomic,
            self.config.log_carbon_to_helium,
            self.table,
            self.helium_reos3,
        )
        self.cached = answer
        return answer

    def with_temperature(self, seed, temperature):
        # The coupled closure constructs its own strict REOS host state.
        return self.chemistry(replace(seed, temperature=np.asarray(temperature)))[0]

    def _structure_sampling_lines(self, atmosphere):
        """Select, once per model, the carbon lines that refine the structure grid.

        The finite line budget is the public DQ structure budget, selected
        flux-weighted over the full declared radiative domain. The opacity
        itself uses every declared carbon line (see :mod:`.opacity`).
        """

        if self.structure_grid_lines is not None:
            return self.structure_grid_lines
        carbon = self.chemistry(atmosphere)[1]
        weights = {
            ("C", i): float(np.max(p / carbon.element_number_density["C"]))
            for i, p in enumerate(carbon.ion_number_density["C"])
        }
        budget, budget_policy, metal_number_fraction = _metal_structure_line_budget(
            self.config.quality,
            {"C": self.config.log_carbon_to_helium},
            None,
        )
        lower, upper = self._ATOMIC_WAVELENGTH_BOUNDS_ANGSTROM
        lines = tuple(selected_metal_lines(
            self.atomic,
            {"C": self.config.log_carbon_to_helium},
            lower,
            upper,
            self._ATOMIC_MINIMUM_OSCILLATOR_STRENGTH,
            budget,
            self.config.effective_temperature,
            weights,
            flux_weighted=True,
        ))
        self.structure_grid_lines = lines
        self.structure_grid_line_policy = {
            "wavelength_bounds_angstrom": [lower, upper],
            "minimum_oscillator_strength": self._ATOMIC_MINIMUM_OSCILLATOR_STRENGTH,
            "maximum_lines": budget,
            "budget_policy": budget_policy,
            "metal_number_fraction": metal_number_fraction,
            "selected_lines": len(lines),
        }
        return lines

    def thermodynamics(self, current):
        # Trace-carbon approximation, as for the DZ adapter: the He-REOS.3
        # host derivatives at the host pressure. No dense-fluid He/C mixture
        # chemistry is added.
        current = self.chemistry(current)[0]
        pressure = np.asarray(current.metadata["dq_helium_host_pressure"])
        _, heat, expansion, gradient, inside = self.helium_reos3.thermodynamics(
            pressure, current.temperature
        )
        if not np.all(inside):
            raise ValueError("DQ He-REOS.3 thermodynamics outside supplied EOS domain")
        # Analytic derivatives of the same smooth interpolant used for
        # the density, never a finite difference across table knots.
        return HeliumThermodynamics(
            specific_heat_constant_pressure=heat,
            density_temperature_derivative=expansion,
            adiabatic_temperature_gradient=gradient,
        )

    def hydrostatic_seed(self, teff, logg, n_depth):
        """Construct the common target-parameter seed used by cold starts."""

        # As for cool DBs, start far above the photosphere: a column-mass
        # top node at tau_R 1e-8 can be buried by the converging structure.
        return helium_continuum_atmosphere(
            teff,
            logg,
            n_depth=n_depth,
            tau_min=self.seed_tau_min,
            correlated_microfields=True,
            metal_database=self.atomic,
            metal_abundances={"C": self.config.log_carbon_to_helium},
            include_dense_helium_metal_ionization=True,
            helium_reos3_table=self.helium_reos3,
        )

    def solve_adaptive_structure(self, seed, wavelength, **options):
        """Run one structure segment with this material's transfer policy.

        Subclasses may provide explicit per-solve radiation and convection
        callbacks through ``options``.  Keeping this dispatch on the material
        avoids process-wide replacement of the shared solver function.
        """

        return solve_adaptive_lte_structure(seed, wavelength, **options)

    def structure_grid(self, seed, n_continuum):
        c = self.config
        lo, hi = self.table.wavelength_angstrom[[0, -1]]
        molecular = np.geomspace(
            lo,
            hi,
            int(np.ceil(c.molecular_structure_resolving_power * np.log(hi / lo))) + 1,
        )
        lines = self._structure_sampling_lines(seed)
        metal, _ = _metal_line_opacity_sampling_grid(
            np.array([line.wavelength_vacuum_angstrom for _, line in lines])
        )
        grid = np.unique(
            np.r_[
                np.geomspace(100, 100000, n_continuum),
                molecular,
                metal,
                np.arange(480, 700.1, 1.0),
            ]
        )
        lower, upper = self.dense_continuum.wavelength_bounds
        return np.unique(np.r_[lower, grid[(grid >= lower) & (grid <= upper)], upper])

    def solve(
        self,
        teff,
        logg,
        *,
        n_depth,
        n_continuum,
        max_iterations,
        n_angle,
        iteration_callback=None,
        initial_temperature=None,
        initial_column_mass=None,
        initial_gas_pressure=None,
        initial_rosseland_optical_depth=None,
        resume_supplied_structure_in_formal_flux_phase=False,
    ):
        if initial_temperature is None:
            seed = self.hydrostatic_seed(teff, logg, n_depth)
        else:
            he = hummer_mihalas_helium_lte(
                initial_temperature, initial_gas_pressure, correlated_microfields=True
            )
            seed = Atmosphere(
                teff,
                logg,
                initial_rosseland_optical_depth,
                initial_column_mass,
                initial_temperature,
                initial_gas_pressure,
                he.mass_density,
                np.zeros(n_depth),
                np.zeros(n_depth),
                he.electron_density,
                {},
                helium_lte_state=he,
            )
        seed = self.with_temperature(seed, seed.temperature)
        wave = self.structure_grid(seed, n_continuum)
        cached_absorption = [None, None]

        def absorption(current):
            value = self.absorption(current, wave)
            cached_absorption[:] = [current, value]
            return value

        def rosseland(current):
            value = (
                cached_absorption[1]
                if cached_absorption[0] is current
                else absorption(current)
            )
            return rosseland_mean_from_opacity_grid(
                wave, value + self.scattering(current, wave), current.temperature
            )

        def solve_step(current_seed, remaining, polish, callback):
            # A lower-domain extension contains extrapolated, unsolved cells,
            # unlike a same-mesh stationarity polish. Initialize convection
            # on that new mesh before enforcing the exact flux equations.
            # This is part of the same cold calculation, not a physics change
            # or a continuation from an external atmosphere.
            return self.solve_adaptive_structure(
                current_seed,
                wave,
                with_temperature=lambda t: self.with_temperature(current_seed, t),
                true_absorption=absorption,
                scattering_opacity=lambda a: self.scattering(a, wave),
                rosseland_opacity=rosseland,
                thermodynamics=self.thermodynamics,
                mixing_length_alpha=self.config.mixing_length_alpha,
                max_iterations=remaining,
                temperature_tolerance=2e-4,
                flux_tolerance=2e-3,
                n_angle=n_angle,
                enforce_local_energy_balance=True,
                # The energy phases constrain the optically thin top; do not
                # spend formal-flux iterations on stationarity there.
                use_completion_flux_handoff=True,
                initial_temperature_was_supplied=polish
                or initial_temperature is not None,
                resume_supplied_structure_in_formal_flux_phase=polish,
                project_initial_convective_gradient=not polish,
                use_initial_bolometric_rescaling=not polish,
                iteration_callback=callback,
                metadata=dict(
                    composition="He/C/C2",
                    eos="He-REOS.3 host + coupled trace-carbon pressure",
                    dq_material_revision=7,
                    c2_dissociation_energy_ev=C2_DISSOCIATION_ENERGY_EV,
                    c2_dissociation_reference=C2_DISSOCIATION_REFERENCE,
                    dq_domain_initialization="recondition extrapolated cells; exact-flux stationarity polish",
                    carbon_abundance=self.config.log_carbon_to_helium,
                    carbon_molecules_in_structure=True,
                    carbon_molecular_opacity=self.table.source,
                    structure_grid_carbon_lines=self.structure_grid_line_policy,
                    c2_line_opacity=(
                        "Swan: line list with thermal Doppler profiles; other "
                        "systems: binned ExoMol 8states cross sections"
                    ),
                    swan_pressure_shift=(
                        "Blouin & Dufour (2019) 0.2 rho eV, averaged over each depth cell"
                    ),
                    dense_helium_continuum=self.dense_continuum.metadata,
                    dense_helium_continuum_sha256=self.dense_continuum.sha256,
                    convection_thermodynamics=(
                        "trace-carbon approximation: He-REOS.3 host derivatives"
                    ),
                    helium_neutral_radius_scale=0.5,
                ),
            )

        return _complete_stationarity(
            solve_step, seed, max_iterations, iteration_callback
        )
