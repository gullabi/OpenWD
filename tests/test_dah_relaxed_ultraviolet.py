"""Opt-in magnetic structure relaxation, Lyman components and the 1000--10500 A synthesis range of the DAH model."""

import numpy as np
import pytest

from wd_spectra import DAHConfig, compute_dah
from wd_spectra._compat import trapezoid
from wd_spectra.atmosphere import gray_hydrogen_atmosphere
from wd_spectra.constants import LIGHT_SPEED
from wd_spectra.magnetic import (
    MagneticPhysics,
    _lyman_templates,
    _translated_profile,
    lyman_manifolds,
    magnetic_structure_hooks,
)
from wd_spectra.magnetic_atomic import read_h2db_energy_database, read_h2db_paschen_brackett_transitions
from wd_spectra.models.common import ModelData
from wd_spectra.spectrum import synthesize_hydrogen_spectrum

DATA = ModelData.default()


@pytest.fixture(scope="module")
def lyman():
    return read_h2db_paschen_brackett_transitions(DATA.lyman_components)


@pytest.fixture(scope="module")
def atmosphere():
    return gray_hydrogen_atmosphere(17_000.0, 8.9, n_depth=24, correlated_microfields=True)


def test_lyman_table_zero_field_strengths_and_h2db_energies(lyman):
    energies = read_h2db_energy_database(DATA.h2db_balmer_subset)
    for upper, total in ((2, 0.41620), (3, 0.07910), (4, 0.02899)):
        group = lyman[1, upper]
        for q in (-1, 0, 1):
            assert sum(np.prod(t.values_at_field(1.0)[:2]) for t in group if t.delta_m == q) == pytest.approx(
                total, rel=2e-3)
    ground = energies.spin_down_energy_rydberg(1, 0, 0, 300.0)
    expected = sorted(energies.spin_down_energy_rydberg(2, 1, m, 300.0) - ground for m in (-1, 0, 1))
    assert sorted(t.values_at_field(300.0)[0] for t in lyman[1, 2]) == pytest.approx(expected, rel=1e-5)


def test_weak_field_lyman_alpha_recovers_the_zero_field_line(atmosphere, lyman):
    templates = _lyman_templates(atmosphere, False)
    wavelength = np.unique(np.concatenate((np.geomspace(700.0, 3_000.0, 8_001), np.arange(1_205.0, 1_226.0, 0.01))))
    opacity = lyman_manifolds(atmosphere, wavelength, 0.01, {(1, 2): lyman[1, 2]}, templates=templates)
    frequency = LIGHT_SPEED / (wavelength * 1e-8)
    zero = _translated_profile(templates[2], wavelength, 0.0)
    for manifold in (opacity.minus, opacity.pi, opacity.plus):
        np.testing.assert_allclose(-trapezoid(manifold, frequency, axis=0), -trapezoid(zero, frequency, axis=0),
                                   rtol=2e-3)


def test_ultraviolet_continuum_joins_the_nonmagnetic_synthesis(atmosphere):
    wavelength = np.array([1_110.0, 1_300.0, 1_500.0, 2_000.0, 3_000.0, 9_000.0, 10_400.0])
    config = DAHConfig(effective_temperature=17_000.0, logg=8.9, magnetic_field_megagauss=0.001)
    magnetic = compute_dah(config, wavelength, initial_atmosphere=atmosphere, relax_atmosphere=False).spectrum
    zero = synthesize_hydrogen_spectrum(atmosphere, wavelength, include_series_pseudocontinuum=True)
    np.testing.assert_allclose(magnetic.continuum_flux_lambda, zero.continuum_flux_lambda, rtol=2e-3)


def test_structure_hooks_reduce_to_a_finite_positive_magnetic_opacity(atmosphere, lyman):
    hooks = magnetic_structure_hooks(
        300.0, MagneticPhysics(*_databases(), include_cyclotron_absorption=True, lyman_transitions=lyman), 17_000.0)
    mesh = hooks["additional_structure_wavelength_angstrom"]
    cyclotron = 1.0711e12 / 3.0e8
    assert np.sum(np.abs(mesh - cyclotron) < 1.0) > 5
    wavelength = np.array([1_300.0, cyclotron, 5_000.0])
    for name in ("continuum_opacity_function", "balmer_opacity_function", "lyman_opacity_function"):
        opacity = hooks[name](atmosphere, wavelength)
        assert opacity.shape == (3, atmosphere.n_depth) and np.all(np.isfinite(opacity)) and np.all(opacity >= 0.0)


def _databases():
    from wd_spectra.magnetic_atomic import read_h2db_transition_database

    return (read_h2db_transition_database(DATA.h2db_balmer_subset), read_h2db_energy_database(DATA.h2db_balmer_subset))


def test_relaxed_structure_field_is_validated():
    with pytest.raises(ValueError, match="relaxed_structure_field_megagauss"):
        compute_dah(DAHConfig(relaxed_structure_field_megagauss=-1.0))


def test_lyman_lines_are_refused_below_the_h2db_regime():
    for fields in (dict(magnetic_field_megagauss=1.0),
                   dict(magnetic_field_megagauss=5.0, relaxed_structure_field_megagauss=0.5)):
        with pytest.raises(ValueError, match="include_lyman_lines"):
            compute_dah(DAHConfig(include_lyman_lines=True, **fields))
