"""Helium continuum opacity of the DQ material, in bounded wavelength batches.

The shared helium continuum (:mod:`wd_spectra.helium`) with the partial-wave
He- free-free shape below John's (1994) 0.5063-micron edge and the supplied
dense-helium correction. Every wavelength has independent continuum
arithmetic, so splitting the wavelength axis changes allocation size, not
populations, source data or quadrature.
"""
import numpy as np
from wd_spectra.helium import helium_continuum_mass_absorption_coefficient

CONTINUUM_BATCH_SIZE = 1024


def helium_continuum_absorption(atmosphere, wavelength, correction=None):
    wave = np.asarray(wavelength, dtype=float)
    if wave.ndim != 1 or np.any(~np.isfinite(wave)) or np.any(wave <= 0):
        raise ValueError('Finite positive 1D wavelengths required')
    if correction is not None:
        correction = np.asarray(correction, dtype=float)
        if correction.shape != (len(wave), atmosphere.n_depth):
            raise ValueError('Expected wavelength-by-depth dense-He correction')
    options = dict(include_electron_scattering=False, include_rayleigh_scattering=False,
                   helium_minus_prescription='partial-wave')
    if len(wave) <= CONTINUUM_BATCH_SIZE:
        return helium_continuum_mass_absorption_coefficient(
            atmosphere, wave, helium_minus_correction=correction, **options)
    result = np.empty((len(wave), atmosphere.n_depth))
    for first in range(0, len(wave), CONTINUUM_BATCH_SIZE):
        selection = slice(first, first+CONTINUUM_BATCH_SIZE)
        dense = None if correction is None else correction[selection]
        result[selection] = helium_continuum_mass_absorption_coefficient(
            atmosphere, wave[selection], helium_minus_correction=dense, **options)
    return result
