"""DQ He- free-free below John's 0.5063-micron edge: the partial-wave shape, as in DZ."""
import numpy as np
import pytest
from wd_spectra import gray_helium_atmosphere
from wd_spectra.helium import helium_continuum_mass_absorption_coefficient
from wd_spectra.models.dq import DQConfig
from wd_spectra._dq.continuum_batches import helium_continuum_absorption


def test_free_free_shape_is_not_a_public_option():
    with pytest.raises(TypeError):
        DQConfig(helium_minus_free_free='automatic')


def test_partial_wave_removes_the_edge_step_and_lowers_blue_opacity():
    a = gray_helium_atmosphere(6000., 8., n_depth=12)
    wave = np.array([4500., 5062.9, 5063.1, 6000.])
    automatic = helium_continuum_mass_absorption_coefficient(
        a, wave, include_electron_scattering=False, include_rayleigh_scattering=False,
        helium_minus_prescription='automatic')
    partial = helium_continuum_absorption(a, wave)
    # Identical on John's (1994) table; below its edge lower and continuous
    # inside his temperature range (hotter deep layers keep the Carbon fit).
    np.testing.assert_array_equal(partial[2:], automatic[2:])
    cool = a.temperature <= 10080.
    assert np.all(partial[0, cool] < automatic[0, cool])
    np.testing.assert_array_equal(partial[0, ~cool], automatic[0, ~cool])
    edge = np.abs(partial[1, cool]/partial[2, cool]-1)
    assert np.max(edge) < 0.01 < np.max(np.abs(automatic[1, cool]/automatic[2, cool]-1))
