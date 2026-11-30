"""Direct coupled column-mass synthesis of the dense-helium worker."""
from dataclasses import dataclass
import numpy as np
import pytest
from wd_spectra.spectrum import Spectrum,planck_lambda_angstrom
from wd_spectra.opacity import optical_depth_from_mass_opacity
from wd_spectra._mass_feautrier import mass_field
from wd_spectra._cool import dense_direct_spectrum as module


@dataclass(frozen=True)
class Atmosphere:
    column_mass:np.ndarray
    temperature:np.ndarray
    metadata:dict


@dataclass(frozen=True)
class Result:
    atmosphere:Atmosphere
    spectrum:Spectrum
    metadata:dict


def test_direct_synthesis_refuses_a_state_not_from_the_worker():
    result=Result(Atmosphere(np.ones(2),np.ones(2),{}),Spectrum(np.ones(2),np.ones(2),{}),{})
    with pytest.raises(ValueError,match='dense-helium worker'):
        module.direct_result(result,8)


@pytest.mark.parametrize('discretization',[None,'optical-depth'])
def test_direct_synthesis_requires_the_column_mass_structure(monkeypatch,discretization):
    metadata={'dense_helium':'test'}
    if discretization is not None:
        metadata['transfer_discretization']=discretization
    result=Result(Atmosphere(np.ones(2),np.ones(2),metadata),Spectrum(np.ones(2),np.ones(2),{}),{})
    with pytest.raises(ValueError,match='column-mass'):
        module.direct_result(result,8)


def test_mass_synthesis_matches_structure_without_changing_it(monkeypatch):
    m=np.geomspace(1e-8,100.,25);t=5000*(1+m)**.1;wave=np.geomspace(1000,1e6,100)
    atmosphere=Atmosphere(m,t,{'dense_helium':'test','transfer_discretization':'column-mass',
                               'radiative_equilibrium_converged':False})
    absorption=np.broadcast_to(np.exp(np.sin(np.arange(25))),(100,25));scattering=absorption*.2
    monkeypatch.setattr(module,'pure_helium_opacities',lambda a,w,**options:(absorption,scattering))
    original=Result(atmosphere,Spectrum(wave,np.ones(100),{'original':True}),{})
    result=module.direct_result(original,8)
    tau=optical_depth_from_mass_opacity(m,absorption+scattering)
    _,field=mass_field(tau,planck_lambda_angstrom(wave[:,None],t[None,:]),absorption,scattering,
                      column_mass=m,n_angle=8,reconstruct_intensity=True)
    np.testing.assert_array_equal(result.spectrum.surface_flux_lambda,field.interface_flux[:,0])
    np.testing.assert_array_equal(original.spectrum.surface_flux_lambda,np.ones(100))
    assert result.atmosphere.temperature is t
    assert not result.atmosphere.metadata['radiative_equilibrium_converged']
    assert result.atmosphere.metadata['positive_intensity_reconstruction'] is True
    assert result.atmosphere.metadata['spectrum_radiation_scale_source_error']<1e-10
