"""Requested gravity must survive hydrostatics, synthesis and native audits."""
import numpy as np
import pytest
from wd_spectra._cool.dense_db_runner import atmosphere_at
from wd_spectra._cool.run_cool_db import commands
from wd_spectra._cool.audit_dense_spectrum import saved_parameters
from wd_spectra._cool.dense_db_driver import parse_arguments


def test_gravity_changes_hydrostatic_mass_not_material_state():
    pressure = np.array([1e6, 1e7, 1e8])
    temperature = np.array([5000., 7000., 10000.])
    tau = np.array([1e-4, .1, 10.])
    a = atmosphere_at(5000., pressure, temperature, tau, logg=8.)
    b = atmosphere_at(5000., pressure, temperature, tau, logg=7.5)
    assert a.logg == 8. and b.logg == 7.5
    np.testing.assert_allclose(a.column_mass * a.gravity, pressure, rtol=1e-14)
    np.testing.assert_allclose(b.column_mass * b.gravity, pressure, rtol=1e-14)
    np.testing.assert_allclose(b.column_mass/a.column_mass, 10**.5, rtol=1e-14)
    np.testing.assert_array_equal(a.mass_density, b.mass_density)
    np.testing.assert_array_equal(a.electron_density, b.electron_density)
    legacy = atmosphere_at(5000., pressure, temperature, tau)
    np.testing.assert_array_equal(a.column_mass, legacy.column_mass)


def test_independent_audit_can_retain_exact_saved_mass_volumes():
    pressure = np.array([1e6, 1e7, 1e8])
    mass = pressure/10**7.75
    a = atmosphere_at(5000., pressure, np.array([5000., 7000., 10000.]),
                      np.array([1e-4, .1, 10.]), logg=7.75, column_mass=mass)
    np.testing.assert_array_equal(a.column_mass, mass)
    assert a.logg == 7.75


@pytest.mark.parametrize('logg', [np.nan, np.inf, -np.inf])
def test_nonfinite_gravity_is_rejected(logg):
    with pytest.raises(ValueError, match='finite'):
        atmosphere_at(5000., np.ones(3), np.full(3,5000.), np.ones(3), logg=logg)


def test_worker_and_audit_commands_share_requested_gravity_and_tables(tmp_path):
    solve, audit = commands(5000, tmp_path/'out', logg=7.75)
    assert solve[solve.index('--logg')+1] == '7.75'
    assert audit[audit.index('--expected-logg')+1] == '7.75'
    for option in ('--interaction-table', '--dense-heminus-ff'):
        assert solve[solve.index(option)+1] == audit[audit.index(option)+1]
    args = parse_arguments(solve[3:])
    assert args.temperature == 5000 and args.logg == 7.75
    assert args.output_root == (tmp_path/'out').resolve()


def test_worker_parser_preserves_gravity_before_temperature(tmp_path):
    args = parse_arguments(['--logg', '7.75', '5000', '--output-root', str(tmp_path),
                            '--interaction-table', 'a.npz', '--dense-heminus-ff', 'b.npz'])
    assert args.temperature == 5000 and args.logg == 7.75


def test_audit_rejects_metadata_structure_and_request_disagreement():
    meta = {'effective_temperature':5000., 'logg':7.75, 'atmosphere':{}}
    saved = {'logg':np.array(7.75), 'effective_temperature':np.array(5000.)}
    assert saved_parameters(meta, saved, 5000., expected_logg=7.75) == (5000.,7.75)
    with pytest.raises(ValueError, match='requested independent audit'):
        saved_parameters(meta, saved, 5000., expected_logg=8.)
    with pytest.raises(ValueError, match='structure logg'):
        saved_parameters(meta, {**saved,'logg':np.array(8.)}, 5000.)
    with pytest.raises(ValueError, match='temperature'):
        saved_parameters(meta, saved, 6000.)
    # A record without the request or structure fields fails loudly.
    with pytest.raises(KeyError):
        saved_parameters({'atmosphere':{}}, saved, 5000.)
    with pytest.raises(KeyError):
        saved_parameters(meta, {}, 5000.)


def test_audit_line_core_grid_integrates_a_thermal_doppler_core():
    import numpy as np
    from wd_spectra._cool.audit_dense_spectrum import with_resolved_line_cores
    from wd_spectra.constants import BOLTZMANN, HELIUM_MASS, LIGHT_SPEED
    from wd_spectra.helium import HELIUM_I_LINES
    from wd_spectra._compat import trapezoid

    temperature = 7200.0
    geometric = np.geomspace(100.0, 1e9, 8000)
    resolved, added = with_resolved_line_cores(geometric, temperature)
    assert added > 0 and np.all(np.diff(resolved) > 0)
    assert np.all(np.isin(geometric, resolved))
    errors = []
    for line in HELIUM_I_LINES:
        center = line.wavelength_vacuum_angstrom
        width = np.sqrt(2 * BOLTZMANN * temperature / HELIUM_MASS) / LIGHT_SPEED * center
        def area(wave):
            return trapezoid(np.exp(-((wave - center) / width) ** 2), wave) / (np.sqrt(np.pi) * width)
        errors.append((abs(area(resolved) - 1), abs(area(geometric) - 1)))
    errors = np.array(errors)
    assert np.max(errors[:, 0]) < 1e-2
    # The geometric audit grid alone misses or overweights the cores.
    assert np.median(errors[:, 1]) > 0.1
