"""Spectrum of the dense-helium DB worker: direct coupled column-mass Feautrier synthesis.

`compute_db` synthesizes the fixed structure with its usual scattering solver.
`direct_result` replaces that spectrum with a direct coupled solve of the
column-mass transfer the structure used, at the structure's angles, and
checks the source equation with an independent prescribed-source solve. The
line-free continuum uses the same transfer. The structure is not changed.
"""
from dataclasses import replace
import numpy as np
from wd_spectra._mass_feautrier import mass_field
from wd_spectra.opacity import optical_depth_from_mass_opacity
from wd_spectra.spectrum import planck_lambda_angstrom
from .audit_dense_spectrum import pure_helium_opacities


def direct_result(result,n_angle):
    atmosphere=result.atmosphere
    if 'dense_helium' not in atmosphere.metadata:
        raise ValueError('direct synthesis requires a dense-helium worker atmosphere')
    if atmosphere.metadata.get('transfer_discretization')!='column-mass':
        raise ValueError('synthesis must use the column-mass transfer of the structure')
    wave=result.spectrum.wavelength_angstrom
    absorption,scattering=pure_helium_opacities(atmosphere,wave)
    depths=optical_depth_from_mass_opacity(atmosphere.column_mass,absorption+scattering)
    planck=planck_lambda_angstrom(wave[:,None],atmosphere.temperature[None,:])
    source,field=mass_field(depths,planck,absorption,scattering,
        column_mass=atmosphere.column_mass,n_angle=n_angle,reconstruct_intensity=True)
    _,independent=mass_field(depths,source,absorption+scattering,np.zeros_like(scattering),
        column_mass=atmosphere.column_mass,n_angle=n_angle,reconstruct_intensity=True)
    # A prescribed-source solve checks transfer closure independently of
    # the coupled J that constructed S; the latter is an algebraic identity.
    closure=source-(absorption*planck+scattering*independent.mean_intensity)/(absorption+scattering)
    error=float(np.max(wave[:,None]*abs(closure))/np.max(wave[:,None]*source))
    if error>1e-10:
        raise RuntimeError('coupled synthesis failed its source-equation check')
    # Line-free continuum with the same transfer.
    continuum_absorption,continuum_scattering=pure_helium_opacities(atmosphere,wave,lines=False)
    continuum_depths=optical_depth_from_mass_opacity(atmosphere.column_mass,
        continuum_absorption+continuum_scattering)
    _,continuum_field=mass_field(continuum_depths,planck,continuum_absorption,continuum_scattering,
        column_mass=atmosphere.column_mass,n_angle=n_angle,reconstruct_intensity=True)
    metadata=dict(spectrum_transfer=f'mass-coupled-feautrier-{n_angle}',
        positive_intensity_reconstruction=True,
        spectrum_source_check='independent prescribed-source formal solve',
        spectrum_radiation_scale_source_error=error,
        compute_db_bolometric_flux=result.spectrum.bolometric_flux)
    spectrum=replace(result.spectrum,surface_flux_lambda=field.interface_flux[:,0],
        continuum_flux_lambda=continuum_field.interface_flux[:,0],
        metadata={**result.spectrum.metadata,**metadata,'n_angle':int(n_angle),
            'continuum_flux':'He continuum with the dissolved-level pseudo-continuum, He Rayleigh '
                'and electron scattering with the same transfer; all lines removed',
            'scattering_source_solver':'direct coupled mass-volume Feautrier',
            'scattering_source_iterations':1,'scattering_source_converged':True})
    return replace(result,spectrum=spectrum,
        atmosphere=replace(atmosphere,metadata={**atmosphere.metadata,**metadata}),
        metadata={**result.metadata,**metadata})
