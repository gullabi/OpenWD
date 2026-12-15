"""Speed of the compiled Stokes cell weights and of the FFT Kramers--Kronig path against the routes they replace.

Both are timed in one process against the replaced code, so the ratio, not the machine, is tested. The margins are
far below the measured gains (x17-x25 measured at these sizes on one core), so a loaded runner does not fail them.
"""

import time

import numpy as np
import pytest

from wd_spectra import magnetic
from wd_spectra import radiative_transfer as rt


def _best_of(function, repeats=3):
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def test_compiled_stokes_cell_weights_are_much_faster_than_the_eigendecomposition(monkeypatch):
    if rt._rt is None or not hasattr(rt._rt, "stokes_cell_weights"):
        pytest.skip("optional C extension is not built")
    rng = np.random.default_rng(29)
    count = 20000
    matrix = np.zeros((count, 4, 4))
    matrix[:, range(4), range(4)] = 1.0
    q, v = 0.6 * rng.uniform(-1.0, 1.0, (2, count))
    rho_q, rho_v = 10.0 ** rng.uniform(-3.0, 3.0, (2, count)) * rng.choice([-1.0, 1.0], (2, count))
    matrix[:, 0, 1] = matrix[:, 1, 0] = q
    matrix[:, 0, 3] = matrix[:, 3, 0] = v
    matrix[:, 1, 2], matrix[:, 2, 1] = rho_v, -rho_v
    matrix[:, 2, 3], matrix[:, 3, 2] = rho_q, -rho_q
    delta = 10.0 ** rng.uniform(-4.0, 2.0, count)
    compiled = _best_of(lambda: rt._exponential_integral_weights(matrix, delta))
    monkeypatch.setattr(rt, "_rt", None)
    eigen = _best_of(lambda: rt._exponential_integral_weights(matrix, delta))
    assert eigen > 5.0 * compiled, (eigen, compiled)


def test_uniform_wavelength_kramers_kronig_is_much_faster_than_the_direct_sum(monkeypatch):
    wavelength = np.arange(3700.0, 6000.0, 0.5)
    lines = sum(1.0 / (1.0 + ((wavelength - centre) / 2.0) ** 2) for centre in (4100.0, 4340.0, 4861.0, 5500.0))
    profile = (0.3 + lines)[:, np.newaxis] * np.linspace(0.5, 2.0, 20)[np.newaxis, :]
    fast = _best_of(lambda: magnetic.frequency_hilbert_dispersion(wavelength, profile))
    monkeypatch.setattr(magnetic, "_uniform_wavelength_block", lambda wavelength: None)
    direct = _best_of(lambda: magnetic.frequency_hilbert_dispersion(wavelength, profile))
    assert direct > 4.0 * fast, (direct, fast)
