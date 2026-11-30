"""He-REOS.3 non-ideal excess over the Hummer--Mihalas EOS (DZ helium hosts)."""

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from wd_spectra import DZConfig
from wd_spectra.constants import BOLTZMANN, HELIUM_MASS
from wd_spectra.dense_eos import read_helium_reos3_table
from wd_spectra.eos import (
    HM_MAX_BOUND_LEVEL,
    _hummer_mihalas_helium_specific_enthalpy,
    hummer_mihalas_helium_lte,
    hummer_mihalas_helium_lte_with_reos3,
    hummer_mihalas_helium_thermodynamics,
)
from wd_spectra.models import ModelData, stellar
from wd_spectra.models.stellar import compute_dz

_HM = dict(correlated_microfields=True, neutral_radius_scale=0.5)
_EX = dict(maximum_level=HM_MAX_BOUND_LEVEL, **_HM)
_GAS = BOLTZMANN / HELIUM_MASS


@pytest.fixture(scope="module")
def table():
    return read_helium_reos3_table(ModelData.default().helium_reos3)


@pytest.fixture(scope="module")
def excess(table):
    return table.with_interpolation("hm-excess")


def test_excess_vanishes_in_dilute_and_ionizing_gas(excess):
    t = np.array([9_000.0, 12_000.0, 15_000.0, 22_000.0, 30_000.0])
    for pressure in (1.0e3, 1.0e5, 1.0e7):
        p = np.full(t.size, pressure)
        a = hummer_mihalas_helium_thermodynamics(t, p, helium_reos3_table=excess, **_HM)
        b = hummer_mihalas_helium_thermodynamics(t, p, **_HM)
        for name in ("specific_heat_constant_pressure", "density_temperature_derivative",
                     "adiabatic_temperature_gradient"):
            assert np.allclose(getattr(a, name), getattr(b, name), rtol=2.0e-3)
        state = hummer_mihalas_helium_lte_with_reos3(t, p, excess, **_HM)
        base = hummer_mihalas_helium_lte(t, p, **_HM)
        assert np.allclose(state.mass_density, base.mass_density, rtol=2.0e-3)


def test_excess_reproduces_the_table_density_on_neutral_isotherms(table, excess):
    for t in (3_000.0, 6_000.0, 10_000.0):
        k = int(np.flatnonzero(table.temperature_grid == t)[0])
        curve = PchipInterpolator(
            np.log(table.pressure_by_temperature[k]), np.log(table.density_by_temperature[k])
        )
        log_p = np.log(10.0) * np.array([8.0, 9.0, 10.0, 11.0, 12.0])
        state = hummer_mihalas_helium_lte_with_reos3(
            np.full(log_p.size, t), np.exp(log_p), excess, **_HM
        )
        assert np.allclose(np.log(state.mass_density), curve(log_p), atol=1.0e-3)


def test_all_derivatives_come_from_one_potential(excess):
    rng = np.random.default_rng(3)
    lp = np.log(10.0) * rng.uniform(6.0, 11.2, 20)
    lt = np.log(10.0) * rng.uniform(3.6, 4.6, 20)
    splines = excess._hm_excess_splines(**_EX)
    value, phi_p, phi_t, phi_tt, phi_pt = splines.evaluate(lp, lt)
    d = 1.0e-5
    f = lambda a, b: splines.evaluate(a, b)[0]
    assert np.allclose((f(lp + d, lt) - f(lp - d, lt)) / (2 * d), phi_p, atol=1e-8)
    assert np.allclose((f(lp, lt + d) - f(lp, lt - d)) / (2 * d), phi_t, atol=1e-8)
    g = lambda a, b, j: splines.evaluate(a, b)[j]
    assert np.allclose((g(lp, lt + d, 2) - g(lp, lt - d, 2)) / (2 * d), phi_tt, atol=1e-7)
    assert np.allclose((g(lp + d, lt, 2) - g(lp - d, lt, 2)) / (2 * d), phi_pt, atol=1e-7)

    t, p = np.exp(lt), np.exp(lp)
    thermo = hummer_mihalas_helium_thermodynamics(t, p, helium_reos3_table=excess, **_HM)

    def enthalpy(temp):
        base, _ = _hummer_mihalas_helium_specific_enthalpy(
            temp, p, maximum_level=HM_MAX_BOUND_LEVEL, neutral_radius_scale=0.5,
            correlated_microfields=True,
        )
        return base - _GAS * temp * excess.hm_excess(p, temp, **_EX)[1]

    def density(temp):
        return hummer_mihalas_helium_lte_with_reos3(temp, p, excess, **_HM).mass_density

    e = 2.0e-4
    heat = (enthalpy(t * np.exp(e)) - enthalpy(t * np.exp(-e))) / (2 * t * np.sinh(e))
    expansion = -(np.log(density(t * np.exp(e))) - np.log(density(t * np.exp(-e)))) / (2 * e)
    assert np.allclose(thermo.specific_heat_constant_pressure, heat, rtol=1e-6)
    assert np.allclose(thermo.density_temperature_derivative, expansion, rtol=1e-6)
    gradient = p * expansion / (density(t) * t * heat)
    assert np.allclose(thermo.adiabatic_temperature_gradient, gradient, rtol=1e-6)
    assert np.all(thermo.specific_heat_constant_pressure > 0.0)
    assert np.all(thermo.density_temperature_derivative > 0.0)


@pytest.mark.parametrize("node", [6_000.0, 10_000.0, 20_000.0])
@pytest.mark.parametrize("pressure", [1.0e7, 3.0e9])
def test_gradient_has_no_kink_at_the_table_isotherms(excess, node, pressure):
    """A +/-2e-4 material probe spanning an isotherm must see the local slope."""

    def gradient(temp):
        return hummer_mihalas_helium_thermodynamics(
            np.array([temp]), np.array([pressure]), helium_reos3_table=excess, **_HM
        ).adiabatic_temperature_gradient[0]

    below = node * np.exp(-2.0e-4)
    local = (gradient(below * np.exp(1e-6)) - gradient(below * np.exp(-1e-6))) / 2e-6
    secant = (gradient(below * np.exp(2e-4)) - gradient(below * np.exp(-2e-4))) / 4e-4
    above = node * np.exp(2.0e-4)
    local_above = (gradient(above * np.exp(1e-6)) - gradient(above * np.exp(-1e-6))) / 2e-6
    assert secant == pytest.approx(local, abs=2e-3)
    assert local_above == pytest.approx(local, abs=2e-2)


def test_hm_excess_enthalpy_helper_is_not_used(excess):
    with pytest.raises(ValueError, match="analytic"):
        _hummer_mihalas_helium_specific_enthalpy(
            np.array([9_000.0]), np.array([1e9]), maximum_level=HM_MAX_BOUND_LEVEL,
            neutral_radius_scale=0.5, correlated_microfields=True, helium_reos3_table=excess,
        )


def test_dz_passes_the_excess_table(monkeypatch):
    class _Stop(Exception):
        pass

    calls = {}

    def solve(solver, *args, **kwargs):
        calls.update(kwargs)
        raise _Stop

    monkeypatch.setattr(stellar, "solve_with_screened_boundary", solve)
    with pytest.raises(_Stop):
        compute_dz(
            DZConfig(effective_temperature=8000.0, logg=7.0, abundances={"Ca": -12.0},
                     log_hydrogen_abundance=None),
            np.array([4000.0, 5000.0]),
        )
    assert calls["helium_reos3_table"].interpolation == "hm-excess"
