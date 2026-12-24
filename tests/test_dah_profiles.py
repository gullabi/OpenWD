"""Independent physical invariants of the released DAH profile kernels."""

from dataclasses import replace

import numpy as np
import pytest

from wd_spectra.kurucz_griem import profile_area, raw_profile, stark_coefficient
from wd_spectra._compat import trapezoid
from wd_spectra.constants import LIGHT_SPEED
from wd_spectra.magnetic import _stimulated_emission_ratio
from wd_spectra.magnetic_atomic import read_h2db_transition_database
from wd_spectra.models.common import ModelData
from wd_spectra.opacity import BALMER_LINES


def test_original_knm_balmer_column():
    # Visually checked against the printed KNMTAB, p.243 of Kurucz (1970).
    np.testing.assert_allclose([stark_coefficient(n) for n in range(3, 8)],
                               [.0125, .0177, .026, .0348, .0493], rtol=0, atol=0)


@pytest.mark.parametrize("n", [3, 4, 6, 12, 22])
def test_symmetric_positive_profile_and_analytic_limits(n):
    nu0 = 3.28805e15 * (.25 - 1/n**2)
    delta = np.r_[0., np.geomspace(1e5, 1e20, 1000)]
    shape = raw_profile(delta, 15000., 1e16, n, nu0)
    assert np.all(np.isfinite(shape)) and np.all(shape > 0)
    np.testing.assert_array_equal(shape, raw_profile(-delta, 15000., 1e16, n, nu0))
    # At zero detuning Q=1, I=0 and p(0)=0.1; core scales as ne^(-2/3).
    assert float(raw_profile(0., 15000., 8e16, n, nu0)) / shape[0] == pytest.approx(.25)
    # Holtsmark far wing, with vanishing impact/far-wing corrections.
    slope = np.log(shape[-1] / shape[-2]) / np.log(delta[-1] / delta[-2])
    assert slope == pytest.approx(-2.5, abs=2e-5)


@pytest.mark.parametrize("n,ne", [(3,1e12),(4,1e16),(6,1e18),(12,1e20),(22,1e16)])
def test_area_normalization_against_independent_dense_frequency_integral(n, ne):
    nu0 = 3.28805e15 * (.25 - 1/n**2)
    scale = nu0**2 * 1.25e-9 * ne**(2/3) * stark_coefficient(n) / 2.997925e18
    beta = np.r_[0., np.geomspace(1e-8,20.,30000), np.geomspace(20.00000001,1e10,30000)]
    delta = scale * beta
    sampled_area = 2 * trapezoid(raw_profile(delta, 15000., ne, n, nu0), delta)
    assert sampled_area / profile_area(15000., ne, n, nu0) == pytest.approx(1., abs=2e-5)


def test_template_support_and_frequency_integrated_lte_strength():
    from wd_spectra.kurucz_griem import kurucz_griem_templates as kurucz_templates
    from wd_spectra.atmosphere import gray_hydrogen_atmosphere
    from wd_spectra.constants import BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE_ESU, PLANCK
    from wd_spectra.opacity import _atmosphere_level_distribution

    atm = gray_hydrogen_atmosphere(15000., 8., n_depth=8, correlated_microfields=True)
    template = kurucz_templates(atm, maximum_upper_level=3)[3]
    wave = template.wavelength_angstrom
    assert wave[0] == pytest.approx(900.)
    assert wave[-1] == pytest.approx(25000.)
    assert np.all(np.diff(wave) > 0)
    population = _atmosphere_level_distribution(atm, 40)
    alpha = BALMER_LINES[0]
    nu0 = LIGHT_SPEED / (alpha.wavelength_vacuum_angstrom * 1e-8)
    expected = (np.pi * ELEMENTARY_CHARGE_ESU**2 / (ELECTRON_MASS * LIGHT_SPEED)
                * alpha.absorption_oscillator_strength * population.population_density[:,1]
                * np.clip(population.occupation_probability[:,2] / population.occupation_probability[:,1],0,1)
                / atm.mass_density * -np.expm1(-PLANCK*nu0/(BOLTZMANN*atm.temperature)))
    area = trapezoid(template.mass_absorption_coefficient[::-1],
                     LIGHT_SPEED/(wave[::-1]*1e-8), axis=0)
    # Optically thin layers keep effectively the whole line inside the
    # template; dense, broad far wings may legitimately leave its support.
    thin = atm.rosseland_optical_depth < .1
    np.testing.assert_allclose(area[thin], expected[thin], rtol=8e-4)


@pytest.mark.parametrize("field", [0.1, 6.13, 50., 100., 437.1])
def test_complete_component_opacity_conserves_parent_line_area(field):
    from wd_spectra.atmosphere import gray_hydrogen_atmosphere
    from wd_spectra.magnetic import BalmerLineTemplate, h2db_balmer_manifolds

    atm = gray_hydrogen_atmosphere(15000., 8., n_depth=8)
    db = read_h2db_transition_database(ModelData.default().h2db_balmer_subset)
    line = BALMER_LINES[0]
    nu0 = LIGHT_SPEED / (line.wavelength_vacuum_angstrom * 1e-8)
    # A compact, unit-area kernel makes the integrated strength independent
    # of the Stark formula and avoids truncating its physical far wings.
    frequency = np.linspace(nu0 - 2e13, nu0 + 2e13, 4001)
    values = np.maximum(1 - np.abs(frequency - nu0) / 1e13, 0.) / 1e13
    template = BalmerLineTemplate(LIGHT_SPEED / frequency[::-1] / 1e-8,
                                  np.repeat(values[::-1, None], atm.n_depth, axis=1))
    components = db.balmer_components(3, line.wavelength_vacuum_angstrom, field, atm.temperature)
    centers = LIGHT_SPEED / (components.wavelength_angstrom * 1e-8)
    grid = np.linspace(centers.min() - 2e13, centers.max() + 2e13, 50001)
    wave = LIGHT_SPEED / grid[::-1] / 1e-8
    arguments = dict(templates={3: template}, maximum_upper_level=3)
    normalized = h2db_balmer_manifolds(atm, wave, field, db, **arguments).isotropic()
    np.testing.assert_allclose(trapezoid(normalized[::-1], grid, axis=0), 1., rtol=2e-5)
    # Normalization must not change subsequent calls or the database.
    again = h2db_balmer_manifolds(atm, wave, field, db, **arguments).isotropic()
    np.testing.assert_array_equal(normalized, again)


def test_public_default_and_paper_prescription_are_explicit():
    from wd_spectra import DAHConfig

    config = DAHConfig()
    assert config.polarized_transfer == "scalar-stokes-i"
    # Since 2026-10-25: RWA bound-free with magnetic EOS populations.
    assert config.include_magnetic_eos and config.include_rwa_photoionization
    assert config.include_centered_motion
    from wd_spectra import DAH_PAPER_PRESCRIPTION, paper_dah_config

    paper = paper_dah_config(effective_temperature=12_000.0)
    assert paper.effective_temperature == 12_000.0
    assert not any((paper.include_magnetic_eos, paper.include_rwa_photoionization,
                    paper.include_centered_motion))
    assert all(getattr(paper, name) == value for name, value in DAH_PAPER_PRESCRIPTION.items())
    assert paper.polarized_transfer == "scalar-stokes-i"
    with pytest.raises(ValueError, match="fixes"):
        paper_dah_config(include_rwa_photoionization=True)
    # The transfer mode is not part of the fixed physics: full Stokes keeps
    # the paper's zero-field EOS and continuum.
    assert "polarized_transfer" not in DAH_PAPER_PRESCRIPTION
    full = paper_dah_config(effective_temperature=12_000.0, polarized_transfer="full-stokes-iquv")
    assert full.polarized_transfer == "full-stokes-iquv"
    assert all(getattr(full, name) == value for name, value in DAH_PAPER_PRESCRIPTION.items())
    assert replace(full, polarized_transfer="scalar-stokes-i") == paper


def test_kurucz_mesh_nodes_near_the_coincidence_limit_pass_the_dispersion_check():
    # The transform tests for coincident nodes with frequencies rounded in other
    # units. Pairs about 64 ulp apart that the mesh keeps must pass that test too.
    from wd_spectra.kurucz_griem import _distinct_frequency_nodes
    from wd_spectra.magnetic import frequency_hilbert_dispersion

    base = np.linspace(3000.0, 9000.0, 1001)
    for ulps in range(60, 70):
        kept = _distinct_frequency_nodes(np.sort(np.concatenate((base, base * (1.0 + ulps * np.finfo(float).eps)))))
        jumps = (np.arange(kept.size) % 2.0)[:, None]
        assert np.all(np.isfinite(frequency_hilbert_dispersion(kept, jumps)))


def test_kurucz_mesh_keeps_no_coincident_frequency_nodes():
    # Per-depth meshes of nearly equal electron density coincide to rounding;
    # straddling the beta=20 jump they would carry two values at one frequency,
    # which the Kramers-Kronig transform rightly rejects.
    from wd_spectra.kurucz_griem import _distinct_frequency_nodes
    from wd_spectra.magnetic import frequency_hilbert_dispersion

    base = np.linspace(4800.0, 4900.0, 101)
    wave = np.sort(np.concatenate((base, base[40:60] * (1.0 + 4.0e-15))))
    kept = _distinct_frequency_nodes(wave)
    frequency = LIGHT_SPEED / (kept * 1e-8)
    assert kept.size == base.size
    assert np.all(-np.diff(frequency) > 64 * np.finfo(float).eps * frequency[:-1])
    # A jump between near-coincident nodes fails before and succeeds after.
    profile = np.where(wave < 4850.0 * (1.0 + 2.0e-15), 1.0, 2.0)[:, None]
    with pytest.raises(ValueError, match="discontinuous"):
        frequency_hilbert_dispersion(wave, profile)
    kept_profile = np.where(kept < 4850.0 * (1.0 + 2.0e-15), 1.0, 2.0)[:, None]
    assert np.all(np.isfinite(frequency_hilbert_dispersion(kept, kept_profile)))


def test_scalar_profile_of_the_area_quadrature_equals_the_array_profile():
    from wd_spectra.kurucz_griem import _scalar_raw_profile, raw_profile

    detuning = np.geomspace(1e4, 3e15, 400)
    for temperature, electron_density in ((5e3, 1e8), (1.7e4, 1e14), (6e4, 1e19)):
        for level in (3, 7, 12):
            rest = 3.28984e15 * (0.25 - 1.0 / level**2)
            scalar = _scalar_raw_profile(temperature, electron_density, level, rest)
            np.testing.assert_allclose([scalar(d) for d in detuning],
                                       raw_profile(detuning, temperature, electron_density, level, rest), rtol=1e-13)


def test_compiled_translated_profile_equals_the_numpy_one(monkeypatch):
    from wd_spectra import magnetic

    if getattr(magnetic._rt, "add_interpolated_rows", None) is None:
        pytest.skip("the C extension is not built")
    rng = np.random.default_rng(5)
    mesh = np.sort(rng.uniform(1_000.0, 9_000.0, 500))
    template = magnetic.BalmerLineTemplate(mesh, rng.uniform(0.0, 1.0, (500, 7)), None)
    wavelength = np.geomspace(300.0, 90_000.0, 2_001)
    scale = rng.uniform(0.0, 3.0, (1, 7))
    results = []
    for rt in (magnetic._rt, None):
        monkeypatch.setattr(magnetic, "_rt", rt)
        output = np.ones((wavelength.size, 7))
        for shift in (0.0, 2.0e14, -3.0e14):
            magnetic._add_translated_profile(output, scale, template, wavelength, shift)
        results.append(output)
    # not bit for bit: a compiler that targets FMA rounds once per multiply-add
    np.testing.assert_allclose(*results, rtol=1e-14)


def test_compiled_humlicek_equals_the_numpy_one(monkeypatch):
    from wd_spectra import _faddeeva as module

    if getattr(module._rt, "humlicek_w4", None) is None:
        pytest.skip("the C extension is not built")
    x = np.concatenate([-np.geomspace(1e8, 1e-8, 300), [0.0], np.geomspace(1e-8, 1e8, 300)])[:, None]
    y = np.concatenate([[0.0], np.geomspace(1e-10, 1e4, 40)])[None, :]
    x, y = np.broadcast_arrays(x, y)
    compiled = module.humlicek_w4(x, y)
    monkeypatch.setattr(module, "_rt", None)
    reference = module.humlicek_w4(x, y)
    np.testing.assert_allclose(compiled.imag, reference.imag, rtol=1e-11)
    np.testing.assert_allclose(compiled.real, reference.real, rtol=1e-11, atol=1e-15)
