"""Native profile kernels preserve the independently evaluated NumPy profiles."""
import sys

import numpy as np
import pytest

from wd_spectra import metals
from wd_spectra.models.common import ModelData
from wd_spectra.models.d6 import _atomic_inputs


@pytest.fixture(scope="module")
def native():
    backend = metals._rt
    if not hasattr(backend, "stark_manifold_bins"):
        pytest.skip("optional Stark C kernels not built")
    return backend


@pytest.fixture(scope="module")
def patterns():
    db = _atomic_inputs(ModelData.default(), ("Mg",))[0]
    ion = db.ions["Mg", 1]
    def pattern(label):
        level = next(level for level in ion.levels if level.label == label)
        return metals.rydberg_stark_manifold(db, ion, level)
    return [pattern("2p6.7g.(2G<9/2>)"), pattern("2p6.10g.(2G<9/2>)"),
            pattern("2p6.4f.(2Fo<7/2>)")]


@pytest.mark.parametrize("lower_index", [None, 2, 0])
@pytest.mark.parametrize("maximum_beta", [0.013, 1.3, 7.13, np.inf])
def test_native_manifold_profile_matches_numpy(native, patterns, monkeypatch,
                                               lower_index, maximum_beta):
    rng = np.random.default_rng(318)
    center = 4333.17
    wave = np.unique(np.r_[np.linspace(center - 20., center + 20., 1301),
                            center - np.geomspace(20., 3000., 300),
                            center + np.geomspace(20., 3000., 300)])
    lower = None if lower_index is None else patterns[lower_index]
    for _ in range(4):
        args = (wave, center, float(10.**rng.uniform(-2., -.5)),
                float(10.**rng.uniform(-3., 1.)), float(10.**rng.uniform(6., 12.)),
                patterns[1], lower, maximum_beta)
        kwargs = dict(correlation=.2, radiator_core_charge=2., support_half_width=3000.)
        monkeypatch.setattr(metals, "_rt", None)
        reference = metals.manifold_quasistatic_line_profile(*args, **kwargs)
        monkeypatch.setattr(metals, "_rt", native)
        actual = metals.manifold_quasistatic_line_profile(*args, **kwargs)
        # Compare the complete profile, including its very faint tail.  The
        # tolerance allows the changed summation order in C bin deposition.
        np.testing.assert_allclose(actual, reference, rtol=2.e-7,
                                   atol=2.e-10*np.max(reference))


def test_native_bins_reject_invalid_shapes_and_nonfinite_tracks(native):
    shift = np.array([[0., 1.], [0., 2.], [0., 3.]])
    weight = np.full_like(shift, .5)
    probability = np.array([.4, .6])
    fraction = np.ones(2)
    args = [shift, weight, None, None, probability, fraction,
            -1., 5., .1, 1., 0., np.empty(101), np.empty(0)]
    native.stark_manifold_bins(*args)
    for index, replacement in [(1, np.ones((2, 2))), (4, np.ones(3)),
                                (11, np.empty(100)), (2, shift)]:
        invalid = list(args)
        invalid[index] = replacement
        with pytest.raises(ValueError):
            native.stark_manifold_bins(*invalid)
    shift[1, 1] = np.nan
    with pytest.raises(ValueError):
        native.stark_manifold_bins(*args)


@pytest.mark.parametrize("kernel", ["frequency_voigt_profile", "stark_manifold_bins"])
def test_native_kernels_release_buffers_on_success_and_failure(native, kernel):
    if kernel == "frequency_voigt_profile":
        original = [np.ones(5), 5., .1, .2, np.empty(5)]
    else:
        original = [np.arange(6., dtype=float).reshape(3, 2), np.full((3, 2), .5),
                    np.zeros((3, 2)), np.full((3, 2), .5), np.array([.4, .6]),
                    np.ones(2), -1., .3, .1, 1., 0., np.empty(7), np.empty(7)]
    indices = [i for i, value in enumerate(original) if isinstance(value, np.ndarray)]
    for failure in [None, *indices]:
        args = list(original)
        if failure is not None:
            args[failure] = args[failure].astype(np.float32)
        before = [sys.getrefcount(args[i]) for i in indices]
        for _ in range(3):
            if failure is None:
                getattr(native, kernel)(*args)
            else:
                with pytest.raises(TypeError):
                    getattr(native, kernel)(*args)
        assert [sys.getrefcount(args[i]) for i in indices] == before


def test_field_cache_uses_complete_physical_state():
    from wd_spectra.eos import hooper_microfield_cumulative_probability
    function = metals._stark_field_probabilities
    function.cache_clear()
    for coupling, cutoff, correlation, charge, stride in [
        (2.e10, 7.13, .2, 2., 1), (3.e10, 7.13, .2, 2., 1),
        (2.e10, 8.13, .2, 2., 1), (2.e10, 7.13, .3, 2., 1),
        (2.e10, 7.13, .2, 1., 1), (2.e10, 7.13, .2, 2., 3),
    ]:
        beta, cdf, probability, fraction = function(coupling, cutoff, correlation, charge, stride)
        expected = hooper_microfield_cumulative_probability(
            np.minimum(metals._STARK_MANIFOLD_FIELD_HZ[::stride]/coupling, cutoff),
            correlation, charge)
        np.testing.assert_array_equal(cdf, expected)
        assert not cdf.flags.writeable and not probability.flags.writeable
        assert not beta.flags.writeable and not fraction.flags.writeable
    assert function.cache_info().misses == 6
    function(2.e10, 7.13, .2, 2., 1)
    assert function.cache_info().hits == 1
