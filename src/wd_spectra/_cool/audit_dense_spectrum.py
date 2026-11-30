"""Independent audit of one saved dense-helium DB worker atmosphere.

The audit reads the worker's ``structure.npz`` and ``metadata.json``, rebuilds
the dense-helium opacities on an independent, broader and finer wavelength
grid (8000 log-spaced points to 10^9 Angstrom plus thermal-Doppler-resolving
samples around every helium line), and solves the column-mass transfer at 8
and 16 angles. It writes ``qualification.json``. The model is numerically
qualified when the structure passed its convergence gates, the audit grid
reaches at least ten times the structure's longest thermal wavelength, the
audit uses more angles than the structure, and every audit solve with at
least the structure's angles keeps the independent cell energy, flux
integral and source equation within tolerance. The saved atmosphere and
spectrum are never relaxed or normalized, and the checks do not validate
missing physics or the depth grid.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from wd_spectra import helium
from wd_spectra.constants import STEFAN_BOLTZMANN
from wd_spectra._compat import trapezoid
from wd_spectra._mass_feautrier import mass_field
from wd_spectra.opacity import optical_depth_from_mass_opacity, electron_scattering_mass_coefficient
from wd_spectra.spectrum import planck_lambda_angstrom
from wd_spectra.radiative_transfer import radiation_field, emergent_flux

WAVELENGTH_COUNT = 8000
MAXIMUM_WAVELENGTH = 1e9
ANGLES = (8, 16)
METHOD = 'mass-coupled-feautrier'


def saved_parameters(metadata, saved, directory_temperature, *, expected_logg=None):
    """Teff and log g of a saved worker run, checked against its structure file."""
    teff = float(metadata['effective_temperature'])
    logg = float(metadata['logg'])
    if not np.isfinite(teff) or teff <= 0 or not np.isfinite(logg):
        raise ValueError('saved temperature and gravity must be finite, with positive temperature')
    if teff != directory_temperature:
        raise ValueError('saved temperature does not match the requested case directory')
    for field, expected in [('logg', logg), ('effective_temperature', teff)]:
        if float(saved[field]) != expected:
            raise ValueError(f'saved structure {field} does not match its metadata')
    if expected_logg is not None and logg != expected_logg:
        raise ValueError('saved gravity does not match the requested independent audit')
    return teff, logg


def with_resolved_line_cores(wave, minimum_temperature):
    """Add Doppler-resolving samples around every line in ``pure_helium_opacities``.

    At the cool, thin surface of a dense DB a He I core is a ~0.1 A thermal
    Doppler profile. A geometric grid with dln(lambda)=0.002 rarely samples
    one, so a top-cell energy integral over it misses most of the line
    opacity the audit itself includes, and its value changes sign as the
    grid is refined. The added offsets run from a tenth of the Doppler
    width at the coolest structure temperature out to 5 A.
    """
    from wd_spectra.atmosphere import _resolved_line_core_wavelengths
    from wd_spectra.constants import HELIUM_MASS
    from wd_spectra.helium_impact import HELIUM_I_IMPACT_LINES
    centers = [line.wavelength_vacuum_angstrom for line in (
        *helium.HELIUM_I_LINES, *HELIUM_I_IMPACT_LINES, *helium.HELIUM_I_RESONANCE_LINES,
        *helium.HELIUM_II_LINES)]
    cores = _resolved_line_core_wavelengths(centers, minimum_temperature, HELIUM_MASS)
    cores = cores[(cores > wave[0]) & (cores < wave[-1])]
    combined = np.unique(np.concatenate((wave, cores)))
    return combined, int(combined.size - wave.size)


def pure_helium_opacities(atmosphere, wave, *, lines=True):
    from wd_spectra.models import ModelData
    from wd_spectra.models.stellar import _helium_tables
    if not lines:
        # Continuum (with the dissolved-level pseudo-continuum) and no lines.
        absorption = helium.helium_continuum_mass_absorption_coefficient(
            atmosphere, wave, include_electron_scattering=False,
            include_rayleigh_scattering=False)
        scattering = (helium.helium_rayleigh_scattering_mass_coefficient(atmosphere, wave)
                      + electron_scattering_mass_coefficient(atmosphere)[None, :])
        return absorption, scattering
    hi, hii = _helium_tables(ModelData.default())
    absorption = helium.helium_continuum_mass_absorption_coefficient(
        atmosphere, wave, include_electron_scattering=False, include_rayleigh_scattering=False)
    absorption += helium.helium_i_line_mass_absorption_coefficient(
        atmosphere, wave, hi, include_occupation_probability=True)
    from wd_spectra.helium_impact import helium_i_impact_line_mass_absorption_coefficient
    absorption += helium_i_impact_line_mass_absorption_coefficient(
        atmosphere, wave, include_occupation_probability=True)
    absorption += helium.helium_i_resonance_line_mass_absorption_coefficient(
        atmosphere, wave, include_occupation_probability=True)
    absorption += helium.helium_ii_line_mass_absorption_coefficient(
        atmosphere, wave, stark_table=hii, include_occupation_probability=True)
    scattering = (helium.helium_rayleigh_scattering_mass_coefficient(atmosphere, wave)
                  + electron_scattering_mass_coefficient(atmosphere)[None, :])
    return absorption, scattering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--interaction-table', type=Path, required=True)
    parser.add_argument('--dense-heminus-ff', type=Path, required=True,
        help='dense-fluid He- free-free factor table; must match the audited run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-logg', type=float,
        help='reject an atmosphere whose recorded gravity differs from the request')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('refusing to overwrite spectrum audit')
    args.output.mkdir(parents=True)
    from . import dense_db_runner as runner
    from .dense_helium_eos import dense_helium_model
    from .dense_helium_scope import dense_eos_scope
    model = dense_helium_model(args.interaction_table, args.dense_heminus_ff)
    meta = json.loads((args.run_directory/'metadata.json').read_text())
    structure = meta['atmosphere']
    if structure['transfer_discretization'] != 'column-mass':
        raise ValueError('the audit requires a column-mass worker atmosphere')
    reconstruct_intensity = bool(structure['positive_intensity_reconstruction'])
    if meta['interaction_table_sha256'] != model.sha256 or meta['physics'] != model.physics:
        raise ValueError('saved state physics do not match diagnostic model')
    with np.load(args.run_directory/'structure.npz') as saved:
        teff, logg = saved_parameters(meta, saved, float(args.run_directory.name), expected_logg=args.expected_logg)
        temperature = saved['temperature']
        pressure = saved['pressure']
        tau = saved['tau']
        density = saved['density']
        column_mass = saved['column_mass']
    wave = np.geomspace(100., MAXIMUM_WAVELENGTH, WAVELENGTH_COUNT)
    wave, line_core_count = with_resolved_line_cores(wave, float(np.min(temperature)))
    with dense_eos_scope(runner, model, opacity_factory=model.opacity_factory):
        atmosphere = runner.atmosphere_at(teff, pressure, temperature, tau,
                                         logg=logg, column_mass=column_mass)
        np.testing.assert_allclose(atmosphere.mass_density, density, rtol=1e-13)
        absorption, scattering = pure_helium_opacities(atmosphere, wave)
    depths = optical_depth_from_mass_opacity(atmosphere.column_mass, absorption+scattering)
    planck = planck_lambda_angstrom(wave[:, None], temperature[None, :])
    target = STEFAN_BOLTZMANN*teff**4
    records=[]
    def save(name, flux, source, field):
        closure = source-(absorption*planck+scattering*field.mean_intensity)/(absorption+scattering)
        # Unweighted relative errors can be enormous where both intensities
        # underflow in the Wien tail. Keep that diagnostic, and separately
        # report its magnitude relative to the global radiation scale.
        scale = float(np.max(wave[:, None]*source))
        row = dict(method=name, flux_ratio=float(trapezoid(flux, wave)/target),
                   maximum_relative_source_equation_error=float(np.max(abs(closure)/np.maximum(source, 1e-300))),
                   radiation_scale_source_equation_error=float(np.max(wave[:, None]*abs(closure))/scale))
        if name.startswith(METHOD):
            from .dense_thermal_verification import thermal_diagnostics
            conv=target*np.asarray(structure['convective_flux_fraction_by_interface'])
            row.update(thermal_diagnostics(wave,depths,planck,field.mean_intensity,
                absorption/(absorption+scattering),conv,
                column_mass=atmosphere.column_mass,absorption=absorption))
            row['mass_conservative_transfer']=True
        records.append(row)
        print(json.dumps(row), flush=True)
        np.savetxt(args.output/(name+'.txt'), np.column_stack((wave, flux)))
        (args.output/'summary.json').write_text(json.dumps(records, indent=2)+'\n')
    # Optical-depth transfer needs strictly increasing tau. Where the upper
    # layers are nearly transparent (mm-cm wavelengths of the extended audit
    # grid), kappa*dm falls below double-precision resolution of the
    # accumulated tau. This comparison is not a qualification gate; record why
    # it is skipped rather than abort the mass-coupled checks below.
    flat = np.diff(depths, axis=-1) <= 0
    if np.any(flat):
        i = int(np.argwhere(flat)[0][0])
        records.append(dict(method='linear-four-sweeps', skipped=True,
            reason=f'optical depth not strictly increasing in double precision for {int(flat.any(axis=1).sum())} '
                   f'wavelengths (first {wave[i]:.4g} A); mass-coupled checks unaffected'))
        print(json.dumps(records[-1]), flush=True)
    else:
        source = planck.copy()
        for _ in range(4):
            field = radiation_field(depths, source, n_angle=4)
            source = (absorption*planck+scattering*field.mean_intensity)/(absorption+scattering)
        save('linear-four-sweeps', emergent_flux(depths, source, n_angle=4), source,
             radiation_field(depths, source, n_angle=4))
    for angles in ANGLES:
        source,field=mass_field(depths,planck,absorption,scattering,column_mass=atmosphere.column_mass,
                               n_angle=angles,reconstruct_intensity=reconstruct_intensity)
        _,independent=mass_field(depths,source,absorption+scattering,np.zeros_like(scattering),
            column_mass=atmosphere.column_mass,n_angle=angles,reconstruct_intensity=reconstruct_intensity)
        save(f'{METHOD}-{angles}', field.interface_flux[:, 0], source, independent)
    # An audit qualifies a numerical result only after checking a broader,
    # independently sampled thermal interval. A spectrum integral alone is
    # not enough, and neither numerical gate validates missing physics.
    original_angles=structure['structure_n_angle']
    checks=[r for r in records if r['method'].startswith(METHOD)
            and int(r['method'].rsplit('-',1)[1])>=original_angles]
    original_maximum=structure['thermal_wavelength_maximum_angstrom']
    broader=bool(MAXIMUM_WAVELENGTH>=10*original_maximum)
    finer_angles=bool(max(ANGLES)>original_angles)
    physical_flag=bool(structure['radiative_equilibrium_converged']
        and structure['maximum_all_depth_total_flux_residual']<.003
        and structure['maximum_relative_cell_energy_balance_residual']<.003
        and structure['radiative_equilibrium_maximum_log_temperature_correction']<.0003)
    thermal_pass=bool(checks and all(r['maximum_independent_cell_energy_defect']<.003 for r in checks))
    flux_pass=bool(checks and all(abs(r['flux_ratio']-1)<.003 for r in checks))
    source_pass=bool(checks and all(r['radiation_scale_source_equation_error']<1e-10 for r in checks))
    qualification=dict(numerically_qualified=(
        physical_flag and broader and finer_angles and thermal_pass and flux_pass and source_pass),
        effective_temperature=teff, logg=logg,
        qualification_scope='fixed-depth Feautrier atmosphere: independent wavelength/angular/source checks only',
        mass_conservative_transfer=True,
        positive_intensity_reconstruction=reconstruct_intensity,
        independent_depth_resolution_verified=False,
        structure_grid_converged=physical_flag,broader_thermal_interval_checked=broader,
        finer_angular_quadrature_checked=finer_angles,structure_angles=original_angles,
        independent_local_energy_verified=thermal_pass,independent_spectrum_flux_verified=flux_pass,
        independent_source_equation_verified=source_pass,validated_full_physics=False,
        structure_maximum_wavelength_angstrom=original_maximum,
        independent_maximum_wavelength_angstrom=MAXIMUM_WAVELENGTH,
        independent_wavelength_count=int(wave.size),independent_angles=list(ANGLES),
        independent_geometric_wavelength_count=WAVELENGTH_COUNT,
        independent_line_cores_resolved=True,
        independent_line_core_wavelength_count=int(line_core_count),
        interaction_table_sha256=model.sha256)
    (args.output/'qualification.json').write_text(json.dumps(qualification,indent=2)+'\n')
    print(json.dumps(qualification),flush=True)


if __name__ == '__main__':
    main()
