"""Worker entry point: extended structure quadrature and column-mass forwarding."""
import numpy as np
import pytest
from wd_spectra import atmosphere
from wd_spectra._cool.dense_db_driver import extend_grid,extended_quadrature


def test_existing_nodes_are_bitwise_preserved():
    old=np.geomspace(100,1e5,600)
    new=extend_grid(old,1e8)
    np.testing.assert_array_equal(new[:len(old)],old)
    assert new[-1]==1e8
    assert np.max(np.diff(np.log(new[len(old)-1:])))<=np.log(old[-1]/old[-2])*(1+1e-11)


def test_extension_is_scoped_and_restored_after_error():
    original=atmosphere.np
    with pytest.raises(RuntimeError):
        with extended_quadrature(1e8):
            assert atmosphere.np.geomspace(100,1e5,600)[-1]==1e8
            np.testing.assert_array_equal(atmosphere.np.geomspace(1,100,10),np.geomspace(1,100,10))
            assert np.geomspace(100,1e5,600)[-1]==1e5
            raise RuntimeError('probe')
    assert atmosphere.np is original


def test_invalid_extent_rejected():
    with pytest.raises(ValueError):extend_grid(np.geomspace(100,1e5,600),1e5)


@pytest.mark.parametrize('temperature', [5000, 8000])
def test_driver_forwards_column_mass_transfer_through_helium_solver(monkeypatch, tmp_path, temperature):
    from wd_spectra import adaptive_structure as adaptive, gray_helium_atmosphere
    from wd_spectra._cool import (
        dense_db_runner as runner,
        dense_helium_eos as worker,
        dense_db_driver as driver,
        dense_direct_spectrum as direct,
    )
    from wd_spectra._cool.mass_transfer import column_mass_transfer
    from wd_spectra.models import stellar
    from wd_spectra._cool.dense_helium_limits import DenseHeliumDomainError

    seed = gray_helium_atmosphere(float(temperature), 8., n_depth=8)
    monkeypatch.setattr(atmosphere, 'helium_continuum_atmosphere',
                        lambda *args, **kwargs: seed)
    calls = []

    def solve(initial, wavelength, **options):
        calls.append((initial, wavelength, options))
        return initial

    monkeypatch.setattr(adaptive, 'solve_adaptive_lte_structure', solve)
    original_config, original_compute = runner.DBConfig, runner.compute_db
    spectra = []

    def screen(*args):
        # The dense worker already chose its grid and has a solved state.
        # A new gray seed can leave the dense EOS's tabulated domain.
        raise DenseHeliumDomainError('unexpected gray-seed screen during fixed synthesis')

    monkeypatch.setattr(stellar, '_db_helium_minus_share', screen)
    monkeypatch.setattr(stellar, '_helium_tables', lambda data: (object(), object()))
    monkeypatch.setattr(stellar, 'warn_if_atmosphere_not_converged', lambda *a: 'stub')
    monkeypatch.setattr(stellar, 'synthesize_helium_spectrum',
                        lambda a, w, **options: spectra.append(options))
    monkeypatch.setattr(direct, 'direct_result', lambda result, *a, **kw: result)

    def run_worker(args):
        # Exercise the real public helium forwarding and the column-mass
        # guard, replacing only the expensive iteration and continuum seed.
        assert args.temperature == temperature and args.logg == 8.
        with column_mass_transfer():
            result = runner.radiative_equilibrium_helium_atmosphere(
                float(temperature), 8., stark_table=object(), n_depth=8,
                n_continuum_wavelength=80, include_lines=False,
                include_helium_ii_lines=False, mixing_length_alpha=None)
        assert result is calls[-1][0]
        config = runner.DBConfig(effective_temperature=temperature, logg=8., quality='production')
        formal = runner.compute_db(config, np.array([4000., 5000.]),
                                   initial_atmosphere=result, relax_atmosphere=False)
        assert formal.config.transfer_discretization == 'column-mass'
        assert formal.metadata['transfer_discretization'] == 'column-mass'
        assert spectra[-1]['transfer_discretization'] == 'column-mass'
        np.testing.assert_array_equal(formal.atmosphere.temperature, result.temperature)
        np.testing.assert_array_equal(formal.atmosphere.column_mass, result.column_mass)

    monkeypatch.setattr(worker, 'solve', run_worker)
    driver.main([str(temperature), '--output-root', str(tmp_path),
                 '--interaction-table', 'table.npz', '--dense-heminus-ff', 'he-minus.npz'])

    assert len(calls) == 1
    initial, wavelength, options = calls[0]
    np.testing.assert_array_equal(initial.column_mass, seed.column_mass)
    np.testing.assert_array_equal(initial.temperature, seed.temperature)
    assert wavelength[-1] == 1e8
    assert options['n_angle'] == 8
    assert options['transfer_discretization'] == 'column-mass'
    metadata = options['metadata']
    assert metadata['thermal_wavelength_maximum_angstrom'] == 1e8
    assert metadata['thermal_wavelength_count'] == len(wavelength)
    assert metadata['structure_n_angle'] == 8
    assert metadata['pseudo_time_initializer_sweeps'] == 80
    assert adaptive.solve_adaptive_lte_structure is solve
    assert runner.DBConfig is original_config and runner.compute_db is original_compute
