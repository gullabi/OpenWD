"""Local-energy proposals that keep the ML2 convective onset nonlinear.

At the top of a convection zone the exact Newton tangent of the ML2 flux is
zero on the radiative side of the onset: in the signed element-velocity
coordinate ``y`` of :mod:`wd_spectra._ml2_auxiliary`, ``F_conv/F = y**3`` for
``y >= 0`` and zero below. A Newton step from a just-subadiabatic interface
therefore cannot see convection switch on. Backtracking along that step
samples the narrow window just past the onset where the root lies with
halving factors, and can shrink the trust region to collapse (cold DB grid
models 7500/6.5, 8500/7.5 and 9000/7.5 after the second Rosseland remesh).

:func:`ml2_onset_direction` instead solves the cheap energy model of the
dense-helium worker (:func:`wd_spectra._cool.inverse_ml2_step.inverse_model`):
transfer and material coefficients linearized at the anchor, and the ML2
gradient-velocity relation solved exactly in ``y``. No material coefficient,
residual, tolerance or acceptance test changes; the outer solver evaluates
and line-searches the proposal on the full equations.

:class:`OnsetProposalBuilder` uses that proposal only after the outer solver
has measured a failure of the linear model at the anchor: a rejected
direction (the builder is called again at an unchanged state), or an accepted
step that needed a line-search factor below one half, for which the legacy
trust update itself halves the radius. It also requires the all-depth
total-flux residual at the anchor to be within the flux tolerance already.
That is the collapse signature (only the local energy at the onset remains),
and it is where a model with linearized transfer is accurate. Far from flux
balance the cheap model's proposals are poor, and alternating them with
rejected Newton directions slows or derails solves that the Newton
direction completes on its own (cold DB 10000/8 and 7500/6, 2026-11-28).
Every other proposal is the caller's base direction. The nonlinear proposal
is marked ``limited``, so it can never certify stationarity; that still
requires a measured base proposal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from .nonlinear import NonlinearProposal

_LOGGER = logging.getLogger(__name__)

# Inner model evaluations per proposal, as in the dense-helium worker. The
# inner model needs no transfer or opacity evaluation.
INNER_MAXIMUM_EVALUATIONS = 100


def ml2_onset_direction(state, evaluation, radius, *, maximum_evaluations=INNER_MAXIMUM_EVALUATIONS):
    """Return the bounded cheap-model proposal in state coordinates and its record."""
    from scipy.optimize import least_squares

    from ._cool.inverse_ml2_step import inverse_model

    model = inverse_model(evaluation)
    result = least_squares(
        lambda z: model(z)[0],
        np.zeros_like(state),
        jac=lambda z: model(z)[1],
        bounds=(-radius, radius),
        x_scale="jac",
        max_nfev=maximum_evaluations,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    values, _, log_temperature_step, _ = model(result.x)
    size = float(np.max(np.abs(log_temperature_step)))
    log_temperature_step = log_temperature_step * min(1.0, radius / max(size, 1e-300))
    step = np.linalg.solve(evaluation.payload["log_temperature_from_state"], log_temperature_step)
    record = dict(
        trust_radius=float(radius),
        inner_evaluations=int(result.nfev),
        inner_status=int(result.status),
        model_residual_maximum=float(np.max(np.abs(values))),
        maximum_log_temperature_step=float(np.max(np.abs(log_temperature_step))),
    )
    return step, record


class OnsetProposalBuilder:
    """Base energy direction, or the nonlinear-ML2 proposal after a measured linear-model failure."""

    def __init__(
        self,
        base: Callable[[np.ndarray, object, np.ndarray, float], object],
        *,
        onset_direction: Callable = ml2_onset_direction,
        flux_tolerance: float | None = None,
    ):
        self._base = base
        self._onset_direction = onset_direction
        self._flux_tolerance = flux_tolerance
        self.flux_gated = 0
        self._anchor: np.ndarray | None = None
        self._backtracked = False
        self.records: list[dict] = []
        self.failures: list[str] = []

    def observe(self, callback):
        """Wrap the solver callback to learn the accepted line-search factor."""

        def observed(record, state, evaluation):
            self._backtracked = 0.0 < record.line_search_factor < 0.5
            if callback is not None:
                callback(record, state, evaluation)

        return observed

    def __call__(self, state, evaluation, jacobian, radius):
        rejected = self._anchor is not None and np.array_equal(state, self._anchor)
        trigger = rejected or self._backtracked
        self._anchor = np.array(state, copy=True)
        self._backtracked = False
        if trigger and not self._flux_balanced(evaluation):
            self.flux_gated += 1
            trigger = False
        if not trigger:
            return self._base(state, evaluation, jacobian, radius)
        try:
            step, record = self._onset_direction(state, evaluation, radius)
        except (RuntimeError, np.linalg.LinAlgError) as error:
            # The inner ML2 compatibility solve failed; keep the base Newton
            # direction rather than substitute any other state.
            self.failures.append(str(error)[:200])
            _LOGGER.info("ML2 onset proposal unavailable (%s); using the Newton direction", error)
            return self._base(state, evaluation, jacobian, radius)
        record["reason"] = "rejected-direction" if rejected else "backtracked-step"
        self.records.append(record)
        _LOGGER.info(
            "ML2 onset proposal after %s: %d inner evaluations, status %d, model residual %.3g, max dlnT %.3g",
            record["reason"], record["inner_evaluations"], record["inner_status"],
            record["model_residual_maximum"], record["maximum_log_temperature_step"],
        )
        return NonlinearProposal(step, limited=True)

    def _flux_balanced(self, evaluation):
        if self._flux_tolerance is None:
            return True
        from .constants import STEFAN_BOLTZMANN

        payload = evaluation.payload
        target = STEFAN_BOLTZMANN * payload["atmosphere"].effective_temperature ** 4
        total = np.asarray(payload["total_flux_interface"], dtype=np.float64)
        return bool(np.max(np.abs(total / target - 1.0)) < self._flux_tolerance)

    def metadata(self):
        return dict(
            proposals=len(self.records),
            failures_outside_flux_balance=self.flux_gated,
            after_rejected_direction=sum(r["reason"] == "rejected-direction" for r in self.records),
            after_backtracked_step=sum(r["reason"] == "backtracked-step" for r in self.records),
            inner_failures=len(self.failures),
            records=tuple(self.records[-8:]),
        )
