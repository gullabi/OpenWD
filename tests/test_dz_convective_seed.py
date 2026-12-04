"""Convective (Schwarzschild-limited) cold seed of helium-host DZ atmospheres."""

import numpy as np
import pytest

from wd_spectra.atmosphere import (
    _schwarzschild_limited_deep_seed,
    helium_continuum_atmosphere,
)
from wd_spectra.models import stellar
from wd_spectra.models.stellar import DZConfig, compute_dz


class _Stop(Exception):
    pass


def test_dz_requests_the_convective_seed(monkeypatch):
    calls = {}

    def solve(solver, *args, **kwargs):
        calls.update(kwargs)
        raise _Stop

    monkeypatch.setattr(stellar, "solve_with_screened_boundary", solve)
    with pytest.raises(_Stop):
        compute_dz(DZConfig(effective_temperature=8000.0, logg=7.0, abundances={"Ca": -12.0},
                            log_hydrogen_abundance=None), np.array([4000.0, 5000.0]))
    assert calls["convective_seed"] is True


def _gray(n=60, tau_max=100.0, kappa=1.0, gravity=1.0e7, teff=8000.0):
    tau = np.geomspace(1.0e-6, tau_max, n)
    temperature = teff * (0.75 * (tau + 2.0 / 3.0)) ** 0.25
    pressure = gravity * tau / kappa
    return tau, pressure, temperature, gravity


def test_helper_follows_the_adiabat_to_the_requested_depth():
    tau, pressure, temperature, gravity = _gray()
    kappa = 1.0

    def adiabatic(temp, press):
        return np.full(np.atleast_1d(temp).shape, 0.1)

    def rosseland(temp, press):
        return np.full(np.atleast_1d(temp).shape, kappa)

    new_tau, new_pressure, new_temperature = _schwarzschild_limited_deep_seed(
        tau, pressure, temperature, gravity, 100.0, adiabatic, rosseland
    )
    start = int(np.searchsorted(tau, 1.0))
    np.testing.assert_array_equal(new_tau[: start + 1], tau[: start + 1])
    np.testing.assert_array_equal(new_temperature[: start + 1], temperature[: start + 1])
    # dlnT/dlnP = min(gray, 0.1) = 0.1 below depth one (the gray value is ~0.25)
    deep = slice(start, None)
    gradient = np.diff(np.log(new_temperature[deep])) / np.diff(np.log(new_pressure[deep]))
    np.testing.assert_allclose(gradient, 0.1, rtol=1e-9)
    # constant opacity: tau grows linearly in mass, so the bottom is the gray bottom
    assert new_tau[-1] == pytest.approx(100.0, rel=1e-4)
    assert new_pressure[-1] == pytest.approx(pressure[-1], rel=1e-4)
    np.testing.assert_allclose(np.diff(np.log(new_pressure[deep])),
                               np.diff(np.log(new_pressure[deep]))[0], rtol=1e-10)


def test_helper_deepens_in_mass_when_the_cool_interior_is_transparent():
    tau, pressure, temperature, gravity = _gray(kappa=1.0)

    def adiabatic(temp, press):
        return np.full(np.atleast_1d(temp).shape, 0.1)

    def rosseland(temp, press):
        # ten times more transparent than the gray seed's material
        return np.full(np.atleast_1d(temp).shape, 0.1)

    new_tau, new_pressure, _ = _schwarzschild_limited_deep_seed(
        tau, pressure, temperature, gravity, 100.0, adiabatic, rosseland
    )
    assert new_pressure[-1] == pytest.approx(10.0 * pressure[-1], rel=0.02)
    assert new_tau[-1] == pytest.approx(100.0, rel=1e-6)
    assert np.all(np.diff(new_tau) > 0) and np.all(np.diff(new_pressure) > 0)


def test_helper_keeps_a_stable_gray_seed():
    tau, pressure, temperature, gravity = _gray()

    def adiabatic(temp, press):
        return np.full(np.atleast_1d(temp).shape, 0.4)

    assert _schwarzschild_limited_deep_seed(
        tau, pressure, temperature, gravity, 100.0, adiabatic, None
    ) is None


def test_cool_helium_seed_is_deeper_and_cooler_below_depth_one():
    kw = dict(n_depth=20, tau_min=1e-8, tau_max=100.0)
    gray = helium_continuum_atmosphere(8000.0, 7.0, **kw)
    seed = helium_continuum_atmosphere(8000.0, 7.0, convective_seed=True, **kw)
    assert "convective_seed_applied" not in gray.metadata
    assert seed.metadata["convective_seed_applied"]
    k = int(np.searchsorted(gray.rosseland_optical_depth, 1.0))
    np.testing.assert_array_equal(seed.temperature[: k + 1], gray.temperature[: k + 1])
    np.testing.assert_array_equal(seed.column_mass[: k + 1], gray.column_mass[: k + 1])
    # The gray law reaches ~23 kK at tau 100, the convective seed ~11 kK, much deeper in mass.
    assert gray.temperature[-1] > 20_000.0
    assert seed.temperature[-1] < 12_000.0
    assert seed.column_mass[-1] > 1.2 * gray.column_mass[-1]
    assert seed.rosseland_optical_depth[-1] == pytest.approx(100.0, rel=1e-6)
    for array in (seed.rosseland_optical_depth, seed.column_mass, seed.gas_pressure):
        assert np.all(np.diff(array) > 0)


def test_convective_helium_seed_rejects_a_hydrogen_host():
    with pytest.raises(ValueError):
        helium_continuum_atmosphere(8000.0, 7.0, n_depth=10, log_hydrogen_abundance=-1.0,
                                    convective_seed=True)
    with pytest.raises(TypeError):
        helium_continuum_atmosphere(8000.0, 7.0, n_depth=10, convective_seed=1)


def test_dz_requests_adiabatic_asymptotic_conditioning(monkeypatch):
    calls = {}

    def solve(solver, *args, **kwargs):
        calls.update(kwargs)
        raise _Stop

    monkeypatch.setattr(stellar, "solve_with_screened_boundary", solve)
    with pytest.raises(_Stop):
        compute_dz(DZConfig(effective_temperature=8000.0, logg=7.0, abundances={"Ca": -12.0},
                            log_hydrogen_abundance=None), np.array([4000.0, 5000.0]))
    assert calls["use_adiabatic_asymptotic_conditioning"] is True


@pytest.mark.parametrize("requested", [False, True])
def test_helium_solver_passes_asymptotic_conditioning_and_seed(monkeypatch, requested):
    import wd_spectra.adaptive_structure as adaptive
    from wd_spectra.atmosphere import radiative_equilibrium_helium_atmosphere

    calls = {}

    def solve(seed, wavelength, **kwargs):
        calls.update(kwargs, seed=seed)
        raise _Stop

    monkeypatch.setattr(adaptive, "solve_adaptive_lte_structure", solve)
    with pytest.raises(_Stop):
        radiative_equilibrium_helium_atmosphere(
            8000.0, 7.0, stark_table=None, n_depth=12, include_lines=False,
            n_continuum_wavelength=80, convective_seed=requested,
            use_adiabatic_asymptotic_conditioning=requested,
        )
    assert calls["use_adiabatic_asymptotic_conditioning"] is requested
    assert ("convective_seed_applied" in calls["metadata"]) is requested
