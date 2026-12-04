"""Fresh transport seed and full physical solve of one dense-helium DB atmosphere.

`run` integrates a hydrostatic ML2/diffusion seed, relaxes it with the public
helium structure solver, and synthesizes the spectrum with `compute_db` on the
fixed structure. Inside the solver it installs the worker's Newton pieces: the
augmented ML2 proposal on exact dense-EOS materials, fixed local-energy row
scales, the measured-step guard, column-mass transfer and the exact dense
material tangent. The dense EOS itself is installed by
`dense_helium_scope.dense_eos_scope`. The seed is an initial state, not a
solution or a fallback; every reported flux residual comes from the non-gray
physical solver.
"""
from dataclasses import replace
import json
import logging
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from wd_spectra._compat import trapezoid
from wd_spectra.atmosphere import (Atmosphere, helium_continuum_atmosphere,
    radiative_equilibrium_helium_atmosphere)
from wd_spectra.constants import STEFAN_BOLTZMANN
from wd_spectra.convection import ml2_temperature_gradient_for_total_flux_from_thermodynamics
from wd_spectra.eos import hummer_mihalas_helium_lte, hummer_mihalas_helium_thermodynamics
from wd_spectra.helium import helium_continuum_mass_absorption_coefficient, rosseland_mean_helium_continuum_opacity
from wd_spectra.models import DBConfig, ModelData, compute_db, save_model_result
from wd_spectra.models.common import _jsonable
from wd_spectra.models.stellar import _helium_tables
from wd_spectra.opacity import optical_depth_from_mass_opacity
from wd_spectra.spectrum import planck_lambda_angstrom

STEP_METHOD = "nonlinear-convection-current-energy"
INNER_MAX_EVALUATIONS = 100
N_DEPTH = 80
BOTTOM_TAU = 100.
MAX_ITERATIONS = 40
# Continuum transfer quadrature of the structure; the spectrum uses 4000 points.
STRUCTURE_WAVELENGTH_COUNT = 600


def atmosphere_at(teff, pressure, temperature, tau, *, logg=8., column_mass=None):
    if not np.isfinite(logg):
        raise ValueError('logg must be finite')
    try:
        gravity = 10.**float(logg)
    except OverflowError as exc:
        raise ValueError('gravity must be finite and positive') from exc
    if not np.isfinite(gravity) or gravity <= 0:
        raise ValueError('gravity must be finite and positive')
    mass = pressure/gravity if column_mass is None else np.asarray(column_mass, dtype=float)
    state = hummer_mihalas_helium_lte(temperature, pressure, correlated_microfields=True)
    return Atmosphere(teff, logg, tau, mass, temperature, pressure,
                      state.mass_density, np.zeros_like(temperature), np.zeros_like(temperature),
                      state.electron_density, {}, helium_lte_state=state)


def transport_seed(teff, n_depth, bottom_tau, *, logg=8.):
    """Hydrostatic ML2/diffusion ODE seed on a Rosseland-depth mesh."""
    print(f"seed: constructing gray surface boundary for {teff:g} K, {n_depth} layers", flush=True)
    gray = helium_continuum_atmosphere(teff, logg, n_depth=n_depth)
    print(f"seed: gray boundary ready; integrating hydrostatic ML2 transport from "
          f"P={gray.gas_pressure[0]:.6g}, T={gray.temperature[0]:.6g}", flush=True)
    target = STEFAN_BOLTZMANN * teff**4
    evaluations = 0

    def rhs(logp, y):
        nonlocal evaluations
        temp = np.array([np.exp(y[0])])
        pressure = np.array([np.exp(logp)])
        point = atmosphere_at(teff, pressure, temp, np.ones(1), logg=logg)
        opacity = rosseland_mean_helium_continuum_opacity(point, n_frequency=160)
        thermo = hummer_mihalas_helium_thermodynamics(temp, pressure, correlated_microfields=True)
        gradient = ml2_temperature_gradient_for_total_flux_from_thermodynamics(
            point, opacity, target, thermo.specific_heat_constant_pressure,
            thermo.density_temperature_derivative, thermo.adiabatic_temperature_gradient)
        evaluations += 1
        if evaluations % 100 == 0:
            print(f"seed: evaluations={evaluations} P={pressure[0]:.4g} T={temp[0]:.4g} tau={y[1]:.4g}", flush=True)
        return [gradient[0], opacity[0] * pressure[0] / point.gravity]

    def bottom(logp, y):
        return y[1] - bottom_tau
    bottom.terminal = True
    bottom.direction = 1
    initial_logp = np.log(gray.gas_pressure[0])
    integrated = solve_ivp(rhs, (initial_logp, initial_logp + 40),
                           [np.log(gray.temperature[0]), gray.rosseland_optical_depth[0]],
                           rtol=1e-5, atol=[1e-7, 1e-9], max_step=.25, first_step=.01,
                           events=bottom, dense_output=True)
    if not integrated.success or not integrated.t_events[0].size:
        raise RuntimeError(f"Transport seed did not reach the lower optical depth: {integrated.message}")
    logp = np.linspace(initial_logp, integrated.t[-1], n_depth)
    requested = np.geomspace(gray.rosseland_optical_depth[0], bottom_tau, n_depth)
    for j in range(1, n_depth-1):
        logp[j] = brentq(lambda x: integrated.sol(x)[1]-requested[j],
                         initial_logp, integrated.t[-1])
    logt, tau = integrated.sol(logp)
    return atmosphere_at(teff, np.exp(logp), np.exp(logt), tau, logg=logg)


def run(args, model):
    """Solve one atmosphere into ``args.output_root/<temperature>``.

    ``args`` holds the worker's command line (temperature, logg, output root
    and input tables); ``model`` is the installed dense-helium EOS.
    """
    if not np.isfinite(args.logg):
        raise ValueError('logg must be finite')
    out = args.output_root / str(args.temperature)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "solver.log").exists():
        raise RuntimeError("Refusing to overwrite an existing run")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "solver.log")])
    (out/'run-options.json').write_text(json.dumps(
        {**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
         'physics': model.physics, 'interaction_table_sha256': model.sha256,
         'source_sha256': model.source_sha256},indent=2)+'\n')
    started = time.monotonic()
    seed = transport_seed(args.temperature, N_DEPTH, BOTTOM_TAU, logg=args.logg)
    provenance = model.physics + ": fresh hydrostatic ML2/diffusion ODE; not a saved atmosphere"
    import wd_spectra.adaptive_structure as adaptive
    from wd_spectra.nonlinear import NonlinearEvaluation
    from .augmented_ml2_step import augmented_step
    from .convective_materials import MaterialCoefficients
    from .dense_helium_materials import DenseExactMaterials
    from .exact_dense_tangent import exact_dense_tangent_scope
    from .mass_transfer import column_mass_transfer
    from .measured_step_guard import require_measured_proposal
    material_context = {}
    original_solve = adaptive.solve_adaptive_lte_structure
    def full_flux(*positional, **kwargs):
        # This worker already owns direct local-energy rows, thermal
        # initialization and measured nonlinear-ML2 proposals. Do not apply
        # the public atomic solver's completion a second time, and solve the
        # full physical flux equations from the fresh seed with no extra
        # formal-flux segments.
        kwargs['enforce_local_energy_balance'] = False
        material_context['materials'] = MaterialCoefficients(
            kwargs['with_temperature'], kwargs['thermodynamics'],
            kwargs['rosseland_opacity'], kwargs['mixing_length_alpha'])
        kwargs.update(use_convective_gradient_preconditioner=False,
                      project_initial_convective_gradient=False,
                      use_initial_bolometric_rescaling=False)
        kwargs['maximum_formal_flux_continuations'] = 0
        kwargs['compute_local_energy_response'] = True
        return original_solve(*positional, **kwargs)
    adaptive.solve_adaptive_lte_structure = full_flux
    original_newton = adaptive.solve_trust_region_newton
    def proposal_newton(initial, evaluate, **options):
        # Neither an analytic seed nor an interpolated/refined structure
        # supplies a measured small correction on the equations just built.
        options["allow_initial_convergence"] = False
        first = evaluate(initial, False)
        if first.payload["energy_balance_is_physical_flux"]:
            print(f"Physical phase: {STEP_METHOD} proposals; all physical gates retained", flush=True)
            # The cheap inner model must use current radiation and
            # material responses, not an earlier accepted atmosphere.
            options["jacobian_refresh_interval"] = 1
            target = STEFAN_BOLTZMANN * args.temperature**4
            scale = first.payload["cell_energy_scale"] / target
            physical_evaluate = evaluate
            def evaluate(state, need_jacobian):
                ev = physical_evaluate(state, need_jacobian)
                payload = {**ev.payload, "diagnostic_fixed_cell_scale": scale}
                normalization = payload["cell_energy_scale"]/target
                values = ev.residual.copy()
                cell_defect = (payload["radiative_cell_energy_defect"]
                               + np.diff(payload["convective_flux_interface"])) / target
                values[:-1] -= cell_defect / normalization
                tangent = None
                if ev.jacobian is not None:
                    tangent = ev.jacobian.copy()
                    tangent[:-1] -= (payload["cell_energy_log_temperature_jacobian"]
                                   @ payload["log_temperature_from_state"]
                                   / target / normalization[:, None])
                    tangent[:-1] += ((cell_defect/normalization)[:, None]
                        * (payload["cell_energy_scale_log_temperature_jacobian"]
                           @ payload["log_temperature_from_state"])
                        / target / normalization[:, None])
                return NonlinearEvaluation(values, tangent, payload)
            physical_convergence = options.get("convergence_test")
            local_tolerance = options.get("residual_tolerance", 2e-3)
            def convergence_test(state, ev, step):
                # Fixed inner scales must not hide a growing
                # relative defect as thermal emission changes.
                local = ev.payload["cell_energy_balance_relative_residual"]
                if np.any(~np.isfinite(local)) or np.max(abs(local)) >= local_tolerance:
                    return False
                physical = NonlinearEvaluation(
                    ev.payload["total_flux_interface"]/target-1, None, ev.payload)
                return (physical_convergence is None
                        or physical_convergence(state, physical, step))
            options["convergence_test"] = convergence_test
            def material_builder(state, ev, jac, radius):
                # Augmented ML2 proposal on the exact dense-EOS materials of
                # the current state, with positive radiative rates.
                materials = DenseExactMaterials(material_context['materials'],
                    np.log(ev.payload['atmosphere'].temperature), radius, bulk=model.bulk)
                actual = NonlinearEvaluation(ev.residual, ev.jacobian,
                    {**ev.payload, 'diagnostic_material_model': materials,
                     'diagnostic_positive_radiative_rates': True})
                direction = augmented_step(state, actual, radius, INNER_MAX_EVALUATIONS)
                ev.payload['diagnostic_augmented_proposed_velocity'] = (
                    actual.payload['diagnostic_augmented_proposed_velocity'].copy())
                return direction
            options['step_builder'] = material_builder
            options = require_measured_proposal(options)
        return original_newton(initial, evaluate, **options)
    adaptive.solve_trust_region_newton = proposal_newton
    print(f"{provenance}: Pbottom={seed.gas_pressure[-1]:.6g} Tbottom={seed.temperature[-1]:.6g} "
          f"rhobottom={seed.mass_density[-1]:.6g}", flush=True)
    def save_diagnostic_structure(name, atmosphere, **metadata):
        np.savez_compressed(out / name, temperature=atmosphere.temperature,
                            gas_pressure=atmosphere.gas_pressure, column_mass=atmosphere.column_mass,
                            rosseland_optical_depth=atmosphere.rosseland_optical_depth,
                            diagnostic_logg=atmosphere.logg, physics=model.physics, **metadata)
    save_diagnostic_structure('seed.npz', seed, diagnostic_seed=provenance)
    he_i, he_ii = _helium_tables(ModelData.default())
    # Entered after the dispatchers above, so that the exact material tangent
    # wraps the raw physical evaluator before the fixed-scale row transform.
    with (out / "iterations.jsonl").open("w") as telemetry, \
            column_mass_transfer(), exact_dense_tangent_scope(model.bulk):
        def report(iteration, atmosphere, diagnostics):
            row = dict(elapsed_seconds=time.monotonic() - started, iteration=iteration,
                       diagnostics=_jsonable(diagnostics))
            telemetry.write(json.dumps(row) + "\n")
            telemetry.flush()
            save_diagnostic_structure('latest-iteration.npz', atmosphere)
            print(json.dumps(row), flush=True)
        relaxed = radiative_equilibrium_helium_atmosphere(
            args.temperature, args.logg, stark_table=he_i, helium_ii_stark_table=he_ii,
            n_depth=N_DEPTH, n_continuum_wavelength=STRUCTURE_WAVELENGTH_COUNT,
            max_iterations=MAX_ITERATIONS, initial_temperature=seed.temperature,
            initial_column_mass=seed.column_mass, initial_gas_pressure=seed.gas_pressure,
            initial_rosseland_optical_depth=seed.rosseland_optical_depth,
            resume_supplied_structure_in_formal_flux_phase=False,
            iteration_callback=report)
    relaxed = replace(relaxed, metadata={**relaxed.metadata,
                      "diagnostic_seed": provenance,
                      "diagnostic_logg": args.logg,
                      "diagnostic_step_method": STEP_METHOD,
                      "diagnostic_inner_max_evaluations": INNER_MAX_EVALUATIONS,
                      "diagnostic_continuation_requires_evaluated_correction": True,
                      "diagnostic_requires_non_trust_limited_correction": True,
                      "diagnostic_energy_balance_form": "flux-minus-current-local-energy"})
    wave = np.geomspace(100, 1e7, 4000)
    config = DBConfig(effective_temperature=args.temperature, logg=args.logg, quality="production")
    result = compute_db(config, wave, initial_atmosphere=relaxed, relax_atmosphere=False)
    save_model_result(result, out)
    absorption = helium_continuum_mass_absorption_coefficient(
        relaxed, wave, include_electron_scattering=False, include_rayleigh_scattering=False)
    tau = optical_depth_from_mass_opacity(relaxed.column_mass, absorption)
    # Conservative vertical escape estimate: oblique paths are longer.
    leakage = trapezoid(np.pi * planck_lambda_angstrom(wave, relaxed.temperature[-1])
                        * np.exp(-tau[:, -1]), wave) / (STEFAN_BOLTZMANN * args.temperature**4)
    spectrum_ratio = float(trapezoid(result.spectrum.surface_flux_lambda, wave)
                           / (STEFAN_BOLTZMANN * args.temperature**4))
    summary = dict(elapsed_seconds=time.monotonic() - started,
                   effective_temperature=args.temperature, logg=args.logg,
                   n_depth=relaxed.n_depth,
                   physics=model.physics,
                   converged=bool(relaxed.metadata["radiative_equilibrium_converged"]),
                   maximum_all_depth_total_flux_residual=relaxed.metadata["maximum_all_depth_total_flux_residual"],
                   maximum_relative_cell_energy_balance_residual=relaxed.metadata[
                       "maximum_relative_cell_energy_balance_residual"],
                   structure_grid_local_energy_verified=bool(relaxed.metadata[
                       "maximum_relative_cell_energy_balance_residual"] < 3e-3),
                   independent_local_energy_verified=None,
                   spectrum_integral_over_sigma_teff4=spectrum_ratio,
                   independent_spectrum_flux_verified=bool(abs(spectrum_ratio-1) < .003),
                   bottom_absorption_escape_bound=float(leakage), metadata=_jsonable(relaxed.metadata))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "metadata"}), flush=True)
