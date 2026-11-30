"""Species-independent interfaces for non-LTE atmosphere calculations.

The rate equations remain species specific, but the atmosphere iteration only
needs their total true absorption, emissivity, and scattering coefficients
(:class:`NLTETransferCoefficients`).  The H, He and metal model atoms of the
DO/DAO, sdB and PG 1159 models share this boundary, the error type for an
inadmissible population solution, and a per-atmosphere coefficient cache.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


class NonphysicalPopulationError(RuntimeError):
    """An SE solution or conservation closure has inadmissible populations.

    Low-level atomic callers still fail. A nonlinear atmosphere adapter may
    translate this specific failure into rejection of a proposed trial; input,
    data and unrelated numerical/programming errors are not included.
    """


@dataclass(frozen=True)
class NLTETransferCoefficients:
    r"""Monochromatic coefficients needed by an NLTE formal solution.

    ``true_absorption`` and ``scattering`` are mass coefficients in
    cm2 g-1.  ``thermal_emissivity`` is the emissivity divided by mass density
    in the same wavelength-intensity convention as ``J_lambda`` times a mass
    coefficient.  Arrays have shape ``(wavelength, depth)``.
    """

    wavelength_angstrom: FloatArray
    true_absorption: FloatArray
    thermal_emissivity: FloatArray
    scattering: FloatArray
    metadata: dict[str, object]

    @property
    def total_extinction(self) -> FloatArray:
        """Return true absorption plus scattering."""

        return self.true_absorption + self.scattering


_HELIUM_LINE_CACHE_KEYS = ("he-i-line", "he-i-resonance", "he-ii-line")


class OpacitySpan:
    """Rows ``start:start+len(block)`` of an otherwise zero (wavelength, depth) array."""

    __slots__ = ("start", "block", "n_wavelength")

    def __init__(self, start, block, n_wavelength):
        self.start = int(start)
        self.block = block
        self.n_wavelength = int(n_wavelength)

    @classmethod
    def from_array(cls, value):
        # Include signed zeros in the span to preserve its exact values.
        rows = np.flatnonzero(np.any((value != 0.0) | np.signbit(value), axis=1))
        start = int(rows[0]) if rows.size else 0
        stop = int(rows[-1]) + 1 if rows.size else 0
        return cls(start, value[start:stop].copy(), value.shape[0])

    @property
    def rows(self):
        return slice(self.start, self.start + self.block.shape[0])


class _FixedTransferCache:
    """Private single-atmosphere, single-grid cache for population iteration."""
    def __init__(self, atmosphere, wavelength, *, compact_helium_lines=False):
        self.atmosphere = atmosphere
        self.wavelength = np.array(wavelength, copy=True)
        self.values = {}
        self.compact_helium_lines = compact_helium_lines

    def validate(self, atmosphere, wavelength):
        if atmosphere is not self.atmosphere or not np.array_equal(wavelength, self.wavelength):
            raise ValueError("atomic transfer cache belongs to a different atmosphere/grid")

    def get(self, key, build):
        if key not in self.values:
            value = build()
            if self.compact_helium_lines and key[0] in _HELIUM_LINE_CACHE_KEYS:
                value = OpacitySpan.from_array(value)
            self.values[key] = value
        return self.values[key]


def _cached_transfer(cache, key, build):
    return build() if cache is None else cache.get(key, build)
