"""Algebra/safety tests do not validate the underlying approximate pair model."""
from types import SimpleNamespace
import numpy as np
import pytest
from wd_spectra._cool.dense_helium_scope import AtomicDenseEOS, TABLE_VERSION, dense_eos_scope
from cool_dense_support import AnalyticBulk


@pytest.fixture
def model(tmp_path):
    t, rho = np.geomspace(3000, 17000, 5), np.geomspace(1e-12, 1.6, 8)
    mu = np.zeros((len(t), len(rho), 2))
    mu[..., 0], mu[..., 1] = rho, -2*rho
    path = tmp_path/'test-table.npz'
    np.savez(path, temperature=t, density=rho, mu=mu, version=TABLE_VERSION)
    return AtomicDenseEOS(AnalyticBulk(), path)


def test_bulk_thermodynamics_and_fail_closed_domain(model):
    t, p = np.array([4000., 6000.]), np.array([1e9, 1e10])
    # The bulk interpolant's own analytic derivatives; no second ideal EOS.
    thermal = model.thermodynamics(t, p)
    expected = model.bulk.thermodynamics(t, p)
    np.testing.assert_array_equal(thermal.adiabatic_temperature_gradient,
                                  expected.adiabatic_temperature_gradient)
    with pytest.raises(ValueError, match='REOS3 domain'):
        model.bulk_state(5000., 1e16)
    with pytest.raises(ValueError, match='HNC table domain'):
        model.excess_potentials(2900., 1e-3)


def test_scope_restores_production_even_after_failure(model):
    from wd_spectra import eos, helium
    original_eos, original_opacity = eos.hummer_mihalas_helium_lte, helium.helium_continuum_mass_absorption_coefficient
    model.lte = lambda *a, **k: None
    runner = SimpleNamespace(hummer_mihalas_helium_lte=original_eos,
        hummer_mihalas_helium_thermodynamics=eos.hummer_mihalas_helium_thermodynamics,
        helium_continuum_mass_absorption_coefficient=original_opacity,
        compute_db=lambda *a, **k: None, save_model_result=lambda *a, **k: None,
        helium_continuum_atmosphere=lambda *a, **k: None,
        radiative_equilibrium_helium_atmosphere=lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        with dense_eos_scope(runner, model,
                                     opacity_factory=lambda original: lambda *a, **k: original(*a, **k)):
            assert eos.hummer_mihalas_helium_lte == model.lte
            assert helium.helium_continuum_mass_absorption_coefficient is not original_opacity
            raise RuntimeError('intentional test exception')
    assert eos.hummer_mihalas_helium_lte is original_eos
    assert helium.helium_continuum_mass_absorption_coefficient is original_opacity
