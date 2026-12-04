"""Domain error of the dense-helium EOS, chemistry and opacity tables.

A trial state outside the support of the REOS.3 interpolant, the HNC
interaction table, the trace-ion chemistry or the dense He- free-free table
raises `DenseHeliumDomainError`.
"""
from wd_spectra.nonlinear import RecoverableEvaluationError


class DenseHeliumDomainError(RecoverableEvaluationError):
    """Reject an out-of-domain trial; never substitute another physical model.

    The nonlinear driver still propagates this error on its initial state.
    Only candidate steps can be rejected and shortened within the SAME EOS.
    """
