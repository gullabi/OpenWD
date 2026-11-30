"""Pseudo-time initialization rows and its hand-off to the static solver."""
import numpy as np
import pytest
from wd_spectra._cool.pseudo_time import physical_rows


def test_rows_use_actual_flux_and_frozen_transport_scale():
    p=dict(radiative_cell_energy_defect=np.array([2.,3.]),
        convective_flux_interface=np.array([0.,5.,7.]),total_flux_interface=np.array([8.,9.,11.]))
    np.testing.assert_allclose(physical_rows(p,np.array([2.,5.]),10.),[3.5,1.,.1])


@pytest.mark.parametrize('domain_limited',[False,True])
def test_local_handoff_still_requires_the_static_solver(tmp_path,monkeypatch,domain_limited):
    from wd_spectra import adaptive_structure as adaptive
    from wd_spectra.nonlinear import NonlinearEvaluation
    from wd_spectra._cool.pseudo_time import pseudo_time_initializer
    calls=[];sentinel=object()
    def static(initial,evaluate,**options):
        calls.append((initial.copy(),options.copy()))
        return sentinel
    monkeypatch.setattr(adaptive,'solve_trust_region_newton',static)
    initial=np.array([1.,2.])
    def evaluate(state,jac):
        return NonlinearEvaluation(np.ones(2),np.eye(2) if jac else None,
            dict(energy_balance_is_physical_flux=True,
                 material_temperature_response_domain_limited=domain_limited,
                 cell_energy_balance_relative_residual=np.array([.5 if domain_limited else 1e-5])))
    with pseudo_time_initializer(30,tmp_path/'telemetry.jsonl'):
        result=adaptive.solve_trust_region_newton(initial,evaluate,residual_tolerance=.003,
            allow_initial_convergence=True)
    assert result is sentinel
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0][0],initial)
    assert calls[0][1]['allow_initial_convergence'] is False
    assert adaptive.solve_trust_region_newton is static
