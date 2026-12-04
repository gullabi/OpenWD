"""tools/compare_dense_depth_resolution.py: shape error and matching discretizations."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from wd_spectra._compat import trapezoid

_PATH = Path(__file__).resolve().parents[1] / "tools/compare_dense_depth_resolution.py"
_SPEC = importlib.util.spec_from_file_location("compare_dense_depth_resolution", _PATH)
compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare)


def _record(**changes):
    atmosphere = dict(transfer_discretization='column-mass', structure_n_angle=8,
                      thermal_wavelength_maximum_angstrom=1e8, thermal_wavelength_count=900)
    atmosphere.update(changes)
    return {'atmosphere': atmosphere}


def test_identical_integrals_do_not_hide_shape_error():
    wave=np.linspace(1000,60000,1000)
    coarse=np.ones(len(wave))
    fine=1+.05*np.sin(2*np.pi*(wave-wave[0])/(wave[-1]-wave[0]))
    result=compare.compare_spectra(wave,coarse,wave,fine,trapezoid(coarse,wave))
    assert abs(result['coarse_flux_ratio']-result['fine_flux_ratio'])<1e-14
    assert not result['independent_depth_resolution_verified']
    assert result['integrated_absolute_spectral_change_over_target']>.03


def test_equal_spectra_pass():
    wave=np.linspace(1000,60000,1000);flux=np.ones(len(wave))
    result=compare.compare_spectra(wave,flux,wave,flux,trapezoid(flux,wave))
    assert result['independent_depth_resolution_verified']


def test_depth_certificate_must_not_mix_transfer_discretizations():
    compare.validate_discretization(_record(), _record())
    with pytest.raises(ValueError, match='same transfer'):
        compare.validate_discretization(_record(), _record(transfer_discretization='optical-depth'))
    with pytest.raises(ValueError, match='quadratures'):
        compare.validate_discretization(_record(), _record(structure_n_angle=16))
    with pytest.raises(KeyError):
        compare.validate_discretization({'atmosphere': {}}, _record())
