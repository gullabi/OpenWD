import numpy as np
import pytest

from wd_spectra._dq.structure_grid import (
    augment_continuum, refined_material, sampling_grid, thinned_grid)


def test_continuum_refinement_preserves_nodes_and_refines_infrared():
    original=np.array([1000.,1250.,3800.,5100.,6800.,100000.])
    refined=augment_continuum(original,4000)
    assert np.all(np.isin(original,refined))
    assert np.all(np.isin(np.geomspace(1000.,100000.,4000),refined))
    assert np.all(np.diff(refined) > 0)
    np.testing.assert_array_equal(augment_continuum(refined,4000),refined)
    limited=augment_continuum([2000.,9000.],4000)
    assert limited[0]==2000. and limited[-1]==9000.


@pytest.mark.parametrize('wave', [[1000., 999.], [1000., np.nan], [0., 1.]])
def test_invalid_grid_rejected(wave):
    with pytest.raises(ValueError):
        augment_continuum(wave, 4000)


def test_opacity_sampling_grid_is_log_uniform_with_endpoints():
    grid = sampling_grid(3800., 6800., 10000., .5)
    count = int(np.ceil(10000.*np.log(6800./3800.)))
    assert grid[0] == 3800. and grid[-1] == 6800. and len(grid) == count+2
    np.testing.assert_allclose(np.diff(np.log(grid[1:-1])), np.log(6800./3800.)/count, rtol=1e-9)
    with pytest.raises(ValueError, match='opacity-sampling'):
        sampling_grid(3800., 6800., 999.)


def test_material_records_the_actual_augmented_grid():
    class Base:
        def __init__(self):
            self.physics_metadata = {'fixed_wavelength_grid': None}
        def structure_grid(self, seed, count):
            return np.array([1000., 2000., 5000., 100000.])
    material = refined_material(Base, 4000)()
    wave = material.structure_grid(None, 300)
    np.testing.assert_array_equal(wave, material.saved_structure_grid)
    assert material.physics_metadata['continuum_sampling_reference_points'] == 4000
    assert len(wave) > 4


@pytest.mark.parametrize('stride', [1, 2, 4, 100])
def test_thinning_keeps_every_nth_node_and_the_last(stride):
    original = np.geomspace(1000., 100000., 20)
    expected = np.unique(np.r_[original[::stride], original[-1]])
    np.testing.assert_array_equal(thinned_grid(original, stride), expected)
    if stride == 1:
        np.testing.assert_array_equal(thinned_grid(original, stride), original)


@pytest.mark.parametrize('stride', [0, -1, 1.5, True])
def test_invalid_structure_stride(stride):
    with pytest.raises(ValueError, match='positive integer'):
        thinned_grid([1., 2.], stride)
    with pytest.raises(ValueError, match='positive integer'):
        refined_material(object, 4000, structure_stride=stride)


@pytest.mark.parametrize('wave', [[1.], [1., 1.], [2., 1.], [0., 1.],
                                 [1., np.nan], [1., np.inf], [[1., 2.]]])
def test_invalid_thinning_grid(wave):
    with pytest.raises(ValueError, match='wavelength grid'):
        thinned_grid(wave, 4)


def test_public_material_thins_once_after_refinement_on_each_domain(tmp_path, monkeypatch):
    """Actual runtime class wiring, without substituting for a cold canary."""
    from wd_spectra._dq import runtime
    from wd_spectra._dq.validation import independent_grid

    class Base:
        def __init__(self):
            self.physics_metadata = {}
        def structure_grid(self, seed, count):
            return seed
        def spectrum(self, atmosphere, wave, n_angle):
            return wave

    material = refined_material(Base, 4000, structure_stride=runtime.STRUCTURE_STRIDE)()
    for original in (np.array([1000., 2000., 5000., 100000.]),
                     np.array([1000., 2222., 4444., 5555., 100000.])):
        full = augment_continuum(original, 4000)
        expected = np.unique(np.r_[full[::4], full[-1]])
        wave = material.structure_grid(original, 300)
        np.testing.assert_array_equal(wave, expected)
        np.testing.assert_array_equal(material.saved_structure_grid, expected)
        assert material.physics_metadata['structure_sampling_stride'] == 4
        assert material.physics_metadata['structure_nodes_before_thinning'] == len(full)
        assert material.physics_metadata['structure_nodes_after_thinning'] == len(expected)
    fine = independent_grid()
    assert len(fine) == 218520
    assert material.spectrum(None, fine, 4) is fine
    assert material.physics_metadata['final_synthesis_thinned'] is False
