"""Pseudo-time initialization of the dense-helium worker, not a static solution.

Before the first static Newton solve on the physical flux equations,
`pseudo_time_initializer` takes up to ``sweeps`` linearly implicit local
pseudo-time steps: positive heating raises log T, cooling lowers it. Each step
is the augmented nonlinear-ML2 proposal with a pseudo-time term, and the
physical radiative and ML2 cell energies are re-evaluated at every trial. A
frozen positive local transport rate is a time preconditioner, not a heat
capacity or a physical evolution time. The sweeps hand the state to the
unmodified static solver once local energy balance is reached. See Kelley &
Keyes (1998), and PETSc TSPSEUDO's one-Newton-step method.
"""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from wd_spectra import adaptive_structure as adaptive
from wd_spectra.constants import STEFAN_BOLTZMANN
from wd_spectra.nonlinear import RecoverableEvaluationError,NonlinearEvaluation
from .augmented_ml2_step import augmented_step
from .dense_helium_limits import DenseHeliumDomainError


def physical_rows(payload,scale,target):
    """Cell energies over a frozen scale, then the bottom stellar-flux row."""
    energy=payload['radiative_cell_energy_defect']+np.diff(payload['convective_flux_interface'])
    return np.r_[energy/scale,payload['total_flux_interface'][-1]/target-1.]


@contextmanager
def pseudo_time_initializer(sweeps,output):
    output=Path(output)
    if output.exists():raise ValueError('refusing to overwrite pseudo-time telemetry')
    output.parent.mkdir(parents=True,exist_ok=True)
    original=adaptive.solve_trust_region_newton
    used=False
    def solve(initial,evaluate,**settings):
        nonlocal used
        first=evaluate(initial,False)
        if used or not first.payload['energy_balance_is_physical_flux']:
            return original(initial,evaluate,**settings)
        used=True;state=initial.copy();step=1.
        with output.open('x') as telemetry:
            for iteration in range(sweeps):
                print(f'PSEUDO TIME initializer {iteration+1}: actual material/transfer Jacobian',flush=True)
                base=evaluate(state,True);p=base.payload
                if p.get('material_temperature_response_domain_limited',False):
                    # Pseudo-time is only a warm-up, not physical evolution.
                    # A thermal transient can approach a table boundary while
                    # the constrained static solution lies inside it. Do not
                    # squeeze that transient against the boundary indefinitely;
                    # hand the SAME valid state to the full flux/energy solve.
                    print('PSEUDO TIME material-domain boundary: handing to full static solve; '
                          'NOT a convergence claim and no EOS substitution',flush=True)
                    break
                if np.max(abs(p['cell_energy_balance_relative_residual']))<settings['residual_tolerance']:
                    print('PSEUDO TIME local balance reached: handing to full static solve; NOT a convergence claim',flush=True)
                    break
                mapping=p['log_temperature_from_state'];logt=np.log(p['atmosphere'].temperature)
                target=STEFAN_BOLTZMANN*p['atmosphere'].effective_temperature**4
                scale=p['cell_energy_scale'].copy()
                residual=physical_rows(p,scale,target)
                accepted=False
                # Permit the full floating-point range of useful halvings;
                # efficient convection can have a much shorter local time
                # scale than a radiative layer. Stop on an unrepresentable
                # temperature step, not an atmosphere-specific retry limit.
                for attempt in range(64):
                    inner=NonlinearEvaluation(base.residual,base.jacobian,{**p,
                        'diagnostic_material_model':p['diagnostic_dense_exact_material_model'],
                        'diagnostic_positive_radiative_rates':True})
                    direction=augmented_step(state,inner,.04,1000,
                        thermal_scaled_compatibility=True,pseudo_time_step=step)
                    delta=mapping@direction
                    if np.any(~np.isfinite(delta)) or np.max(abs(delta))>.04:
                        if attempt%4==0:
                            print(f'PSEUDO TIME retry {attempt+1}: step={step:g}, temperature bound',flush=True)
                        step*=.5;continue
                    try:
                        candidate=state+np.linalg.solve(mapping,delta)
                        if np.array_equal(mapping@candidate,mapping@state):
                            print('PSEUDO TIME step is below temperature resolution',flush=True)
                            break
                        trial=evaluate(candidate,False)
                    except (DenseHeliumDomainError,RecoverableEvaluationError):
                        step*=.5;continue
                    updated=physical_rows(trial.payload,scale,target)
                    temporal=updated.copy();temporal[:-1]-=delta[:-1]/step
                    relative_error=float(np.max(abs(temporal))/max(np.max(abs(residual)),1e-12))
                    if relative_error>.25:
                        if attempt%4==0:
                            print(f'PSEUDO TIME retry {attempt+1}: step={step:g}, temporal defect={relative_error:g}',flush=True)
                        step*=.5;continue
                    accepted=True;state=candidate
                    row=dict(initialization_only=True,static_convergence_claim=False,sweep=iteration+1,
                        pseudo_time_step=step,nonlinear_temporal_defect=relative_error,
                        maximum_log_temperature_change=float(np.max(abs(delta))),
                        maximum_local_energy=float(np.max(abs(trial.payload['cell_energy_balance_relative_residual']))),
                        maximum_stellar_flux_defect=float(np.max(abs(trial.payload['total_flux_interface']/target-1))),
                        surface_temperature=float(trial.payload['atmosphere'].temperature[0]))
                    telemetry.write(json.dumps(row)+'\n');telemetry.flush()
                    print('PSEUDO TIME (not converged): '+json.dumps(row),flush=True)
                    atmosphere=trial.payload['atmosphere']
                    np.savez_compressed(output.with_suffix('.npz'),temperature=atmosphere.temperature,
                        gas_pressure=atmosphere.gas_pressure,
                        column_mass=atmosphere.column_mass,
                        rosseland_optical_depth=atmosphere.rosseland_optical_depth,
                        initialization_only=True,static_convergence_claim=False)
                    # Nonlinear temporal-defect control, not a requirement
                    # that static energy decrease during a thermal transient.
                    if relative_error<.0625:step*=2.
                    break
                if not accepted:
                    print('PSEUDO TIME initializer cannot take a resolved admissible step',flush=True)
                    break
                if row['maximum_local_energy']<1e-4 and row['maximum_stellar_flux_defect']<1e-4:
                    break
        settings['allow_initial_convergence']=False
        return original(state,evaluate,**settings)
    with patch.object(adaptive,'solve_trust_region_newton',solve):
        yield
