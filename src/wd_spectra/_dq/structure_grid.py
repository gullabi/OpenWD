"""Wavelength grids of the DQ structure iterations.

``sampling_grid`` is the optical opacity-sampling grid. ``refined_material``
adds a parameter-independent continuum grid to the material's structure grid
and then keeps every ``structure_stride``-th node for the structure
iterations. The final synthesis always uses its own full grid. Opacity
physics and convergence gates do not depend on these grids, and no saved
spectrum is needed.
"""

import numpy as np


def sampling_grid(lo, hi, resolving_power, phase=0.0):
    """Log-uniform grid at ``resolving_power``, offset by ``phase`` of one step."""
    if not (0 < lo < hi and resolving_power >= 1000 and 0 <= phase < 1):
        raise ValueError("Invalid opacity-sampling grid")
    count = int(np.ceil(resolving_power * np.log(hi / lo)))
    step = np.log(hi / lo) / count
    inside = lo * np.exp((np.arange(count) + phase) * step)
    return np.unique(np.r_[lo, inside, hi])


def augment_continuum(wavelength, points):
    """Retain every input node and add geomspace(1000, 100000, points) inside it."""
    if points < 2:
        raise ValueError('Continuum reference mesh requires at least two points')
    wave = np.asarray(wavelength, float)
    if (wave.ndim != 1 or len(wave) < 2 or np.any(~np.isfinite(wave))
            or np.any(wave <= 0) or np.any(np.diff(wave) <= 0)):
        raise ValueError('Expected finite ordered positive wavelength grid')
    reference = np.geomspace(1000., 100000., points)
    extra = reference[(reference >= wave[0]) & (reference <= wave[-1])]
    return np.unique(np.r_[wave, extra])


def thinned_grid(wavelength, stride):
    """Keep every nth node and both endpoints; never alter final synthesis."""
    if type(stride) is not int or stride < 1:
        raise ValueError('positive integer structure stride required')
    wave = np.asarray(wavelength, float)
    if (wave.ndim != 1 or len(wave) < 2 or np.any(~np.isfinite(wave))
            or np.any(wave <= 0) or np.any(np.diff(wave) <= 0)):
        raise ValueError('Expected finite ordered positive wavelength grid')
    return np.unique(np.r_[wave[::stride], wave[-1]])


def refined_material(base, points, *, structure_stride=1):
    """Subclass ``base`` with the continuum-refined, thinned structure grid."""
    if type(structure_stride) is not int or structure_stride < 1:
        raise ValueError('positive integer structure stride required')

    class RefinedStructureGrid(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.physics_metadata.update(
                structure_sampling_stride=structure_stride,
                structure_sampling_rule='every nth refined node plus both endpoints',
                final_synthesis_thinned=False,
                continuum_sampling_reference_points=points,
                continuum_sampling_rule='union existing grid with geomspace(1000,100000,N)')

        def structure_grid(self, seed, count):
            original = super().structure_grid(seed, count)
            full = augment_continuum(original, points)
            wave = thinned_grid(full, structure_stride)
            self.saved_structure_grid = wave
            self.physics_metadata.update(structure_nodes_before_thinning=len(full),
                                         structure_nodes_after_thinning=len(wave))
            print(f'Continuum structure refinement: {len(original)} -> {len(full)}; '
                  f'stride {structure_stride}: {len(wave)} wavelengths', flush=True)
            return wave
    return RefinedStructureGrid
