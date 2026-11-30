"""Exact-tangent, merit and limited-proposal contracts of the trust-region driver."""
import numpy as np
import pytest
from wd_spectra.nonlinear import NonlinearEvaluation, NonlinearProposal, solve_trust_region_newton


def test_fresh_analytic_jacobian_is_not_overwritten_by_previous_secant():
    seen=[]
    def evaluate(x,need):
        return NonlinearEvaluation(x**3-1,np.diag(3*x*x) if need else None,{})
    def propose(x,ev,j,radius):
        seen.append((j.copy(),np.diag(3*x*x)))
        return np.linalg.solve(j,-ev.residual)
    solve_trust_region_newton(np.array([2.,1.]),evaluate,step_builder=propose,
        maximum_iterations=2,initial_trust_radius=1.,maximum_trust_radius=1.,
        jacobian_refresh_interval=1,broyden_updates=False)
    assert len(seen)==2
    for actual,expected in seen:np.testing.assert_array_equal(actual,expected)


def test_rejected_trials_do_not_modify_exact_tangent_policy():
    matrices=[]
    def evaluate(x,need):return NonlinearEvaluation(x-1,np.eye(2) if need else None,{})
    def propose(x,ev,j,radius):
        matrices.append(j.copy());return np.array([-radius,0.])
    result=solve_trust_region_newton(np.array([0.,1.]),evaluate,step_builder=propose,
        maximum_iterations=3,broyden_updates=False,finite_difference_fallback_step=None)
    assert not result.converged
    assert result.diagnostics.rejected_trial_evaluations>0
    for actual in matrices:np.testing.assert_array_equal(actual,np.eye(2))


def test_bounded_least_squares_acceptance_uses_its_own_objective():
    start=np.array([1.,0.,0.,0.]);end=np.array([.7,.49,.49,.49])
    def evaluate(x,need):
        jac=np.eye(4);jac[:,0]=end-start
        return NonlinearEvaluation(start+x[0]*(end-start),jac if need else None,{})
    options=dict(maximum_iterations=1,initial_trust_radius=1.,maximum_trust_radius=1.,
        step_builder=lambda *args:np.array([1.,0.,0.,0.]),broyden_updates=False)
    rms_max=solve_trust_region_newton(np.zeros(4),evaluate,**options)
    squared=solve_trust_region_newton(np.zeros(4),evaluate,merit_function='least-squares',**options)
    assert rms_max.history[0].line_search_factor==1.
    assert squared.history[0].line_search_factor==.5
    assert np.mean(squared.evaluation.residual**2)<np.mean(start**2)
    assert not squared.converged  # Physical max-residual test remains independent.


@pytest.mark.parametrize('maximum_iterations',[1,2])
def test_small_limited_accepted_step_cannot_certify_stationarity(maximum_iterations):
    def evaluate(x,need):return NonlinearEvaluation(x,np.eye(2) if need else None,{})
    result=solve_trust_region_newton(np.array([1e-4,0.]),evaluate,
        maximum_iterations=maximum_iterations,allow_initial_convergence=False,
        step_builder=lambda *args:NonlinearProposal(np.array([-1e-8,0.]),True))
    assert not result.converged
    assert result.history and all(r.proposal_limited for r in result.history)


@pytest.mark.parametrize('maximum_iterations', [1, 2])
def test_limited_physical_certificate_is_consistent_at_iteration_limit(maximum_iterations):
    def evaluate(x, need):
        return NonlinearEvaluation(x, np.eye(2) if need else None, {})
    options = dict(
        maximum_iterations=maximum_iterations,
        allow_initial_convergence=False,
        step_builder=lambda *args: NonlinearProposal(np.array([-1e-8, 0.]), True),
        converge_when_proposal_limited=True,
    )
    accepted = solve_trust_region_newton(
        np.array([1e-4, 0.]), evaluate,
        convergence_test=lambda *args: True, **options,
    )
    assert accepted.converged
    assert accepted.iterations == 1
    assert accepted.history[0].proposal_limited
    refused = solve_trust_region_newton(
        np.array([1e-4, 0.]), evaluate,
        convergence_test=lambda *args: False, **options,
    )
    assert not refused.converged


@pytest.mark.parametrize('settings',[dict(merit_function='invalid'),
    dict(broyden_updates=1)])
def test_invalid_policies_fail_before_evaluation(settings):
    def forbidden(*args):raise AssertionError('invalid policy evaluated')
    with pytest.raises(ValueError):solve_trust_region_newton(np.zeros(2),forbidden,**settings)
