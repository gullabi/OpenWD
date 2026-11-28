import numpy as np

from wd_spectra._ml2_onset_proposal import OnsetProposalBuilder
from wd_spectra.nonlinear import (
    NonlinearEvaluation,
    NonlinearIteration,
    NonlinearProposal,
    solve_trust_region_newton,
)


def _record(factor):
    return NonlinearIteration(
        iteration=1, residual_rms=0.0, residual_maximum=0.0, maximum_step=0.0,
        trust_radius=0.04, line_search_factor=factor, jacobian_recomputed=True,
        residual_merit=0.0, worst_residual_index=0, rejected_trial_evaluations=0,
        model_agreement=None,
    )


def _builder(onset=None):
    calls = []

    def base(state, ev, jac, radius):
        calls.append("base")
        return np.full_like(state, 0.5)

    def onset_direction(state, ev, radius):
        calls.append("onset")
        return np.full_like(state, -radius), dict(
            trust_radius=radius, inner_evaluations=3, inner_status=1,
            model_residual_maximum=0.0, maximum_log_temperature_step=radius)

    builder = OnsetProposalBuilder(base, onset_direction=onset or onset_direction)
    return builder, calls


def test_onset_proposal_only_after_a_measured_linear_model_failure():
    builder, calls = _builder()
    observe = builder.observe(None)
    a, b, c, d = (np.full(3, value) for value in (0.0, 1.0, 2.0, 3.0))
    assert not isinstance(builder(a, None, None, 0.04), NonlinearProposal)
    observe(_record(1.0), b, None)
    builder(b, None, None, 0.04)
    # Called again at the unchanged anchor: the previous direction was rejected.
    proposal = builder(b, None, None, 0.01)
    assert isinstance(proposal, NonlinearProposal) and proposal.limited
    np.testing.assert_array_equal(proposal.direction, np.full(3, -0.01))
    # An accepted step that needed a factor below one half also triggers it.
    observe(_record(0.25), c, None)
    assert isinstance(builder(c, None, None, 0.02), NonlinearProposal)
    # A factor of one half does not, and neither does the stationary record.
    observe(_record(0.5), d, None)
    builder(d, None, None, 0.02)
    observe(_record(0.0), a, None)
    builder(a, None, None, 0.02)
    assert calls == ["base", "base", "onset", "onset", "base", "base"]
    meta = builder.metadata()
    assert (meta["proposals"], meta["after_rejected_direction"], meta["after_backtracked_step"]) == (2, 1, 1)
    assert meta["inner_failures"] == 0


def test_failed_inner_model_keeps_the_newton_direction():
    def failing(state, ev, radius):
        raise RuntimeError("Inner ML2 compatibility did not solve")

    builder, calls = _builder(failing)
    state = np.zeros(2)
    builder(state, None, None, 0.04)
    direction = builder(state, None, None, 0.04)
    assert not isinstance(direction, NonlinearProposal)
    assert calls == ["base", "base"]
    assert builder.metadata()["inner_failures"] == 1
    assert builder.metadata()["proposals"] == 0


def test_onset_proposals_drive_a_blind_onset_solve_and_never_certify():
    # First "interface": the radiative balance alone wants x = 2, but a stiff
    # cubic onset at x = 1 carries the flux, so the root lies just above 1.
    # The exact tangent is blind to the onset from the radiative side. The
    # second unknown is an ordinary linear equation. (One interface alone
    # recovers without the onset model; the coupled atmosphere does not.)
    stiffness = 1.0e12

    def onset_residual(x):
        return x - 2.0 + stiffness * max(x - 1.0, 0.0) ** 3

    def evaluate(state, need_jacobian):
        values = np.array([onset_residual(state[0]), state[1] - 0.3])
        jac = None
        if need_jacobian:
            jac = np.diag([1.0 + 3.0 * stiffness * max(state[0] - 1.0, 0.0) ** 2, 1.0])
        return NonlinearEvaluation(values, jac, None)

    def newton(state, ev, jac, radius):
        return np.linalg.solve(jac, -ev.residual)

    def onset_direction(state, ev, radius):
        # Exact model solve inside the trust box, as the cheap ML2 model does
        # across the onset.
        lo, hi = state[0], state[0] + radius
        if onset_residual(hi) < 0.0:
            x_step = radius
        else:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if onset_residual(mid) < 0.0 else (lo, mid)
            x_step = 0.5 * (lo + hi) - state[0]
        step = np.array([x_step, float(np.clip(0.3 - state[1], -radius, radius))])
        return step, dict(
            trust_radius=radius, inner_evaluations=200, inner_status=1,
            model_residual_maximum=0.0, maximum_log_temperature_step=float(np.max(abs(step))))

    builder = OnsetProposalBuilder(newton, onset_direction=onset_direction)
    result = solve_trust_region_newton(
        np.array([0.9, 0.0]), evaluate, maximum_iterations=60, residual_tolerance=1e-6,
        step_tolerance=1e-6, initial_trust_radius=0.04, maximum_trust_radius=0.12,
        jacobian_refresh_interval=1, broyden_updates=False, allow_initial_convergence=False,
        require_unrestricted_step=True, require_measured_stationarity=True,
        finite_difference_fallback_step=None,
        step_builder=builder, callback=builder.observe(None),
    )
    assert result.converged
    assert result.diagnostics.terminal_reason in ("stationary-residual-converged", "residual-and-step-converged")
    assert builder.metadata()["proposals"] >= 1
    limited = [record.proposal_limited for record in result.history]
    assert any(limited)
    # Stationarity is measured by a Newton proposal, never a limited one.
    assert not limited[-1]
    assert abs(onset_residual(result.state[0])) < 1e-6


def test_onset_proposal_requires_converged_all_depth_flux():
    from types import SimpleNamespace
    from wd_spectra.constants import STEFAN_BOLTZMANN

    calls = []

    def base(state, ev, jac, radius):
        calls.append("base")
        return np.zeros_like(state)

    def onset_direction(state, ev, radius):
        calls.append("onset")
        return np.zeros_like(state), dict(
            trust_radius=radius, inner_evaluations=1, inner_status=1,
            model_residual_maximum=0.0, maximum_log_temperature_step=0.0)

    target = STEFAN_BOLTZMANN * 8000.0**4
    def evaluation(flux_error):
        return NonlinearEvaluation(np.zeros(3), None, dict(
            atmosphere=SimpleNamespace(effective_temperature=8000.0),
            total_flux_interface=target * (1.0 + np.array([0.0, flux_error, 0.0]))))

    builder = OnsetProposalBuilder(base, onset_direction=onset_direction, flux_tolerance=3e-3)
    state = np.zeros(3)
    far = evaluation(0.5)
    builder(state, far, None, 0.04)
    # A rejected direction far from flux balance keeps the Newton direction.
    assert not isinstance(builder(state, far, None, 0.01), NonlinearProposal)
    near = evaluation(1e-3)
    assert isinstance(builder(state, near, None, 0.0025), NonlinearProposal)
    assert calls == ["base", "base", "onset"]
    assert builder.metadata()["failures_outside_flux_balance"] == 1
