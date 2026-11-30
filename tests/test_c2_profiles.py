"""Tabulated C2 components and the Swan density shift, independent of observed stars."""

import numpy as np
from dataclasses import replace
import pytest
from wd_spectra.carbon_molecular import C2CrossSectionTable
from wd_spectra.c2_profiles import C2RotationalProfiles, swan_density_shift_wavenumber


def synthetic_table():
    nu = np.geomspace(19800, 20200, 1001)
    strengths = np.zeros((len(nu), 2))
    strengths[len(nu) // 2, :] = 1e-17
    return C2CrossSectionTable(
        1e8 / nu[::-1],
        np.array([5000.0, 10000.0]),
        strengths,
        np.array([5000.0, 10000.0]),
        np.array([1000.0, 2000.0]),
    )


def test_rotational_components_require_overlap_data():
    original = synthetic_table()
    with pytest.raises(ValueError, match="rebuild"):
        C2RotationalProfiles(original)
    overlap = np.roll(original.cross_section, 7, axis=0) * 0.4
    both = replace(
        original,
        swan_cross_section=0.4 * original.cross_section,
        swan_rotational_overlap_cross_section=overlap,
    )
    wave = both.wavelength_angstrom
    profile = C2RotationalProfiles(both)
    np.testing.assert_allclose(
        profile.cross_section(wave, [5000])[:, 0],
        0.6 * original.cross_section[:, 0] + overlap[:, 0],
        rtol=1e-14,
    )
    np.testing.assert_array_equal(both.cross_section, original.cross_section)
    with pytest.raises(ValueError):
        both.swan_rotational_overlap_cross_section[:] = 0
    with pytest.raises(ValueError, match="rotational-overlap"):
        replace(original, swan_rotational_overlap_cross_section=overlap)


def test_dual_profile_table_round_trip_keeps_profiles_separate(tmp_path):
    from wd_spectra.carbon_molecular import read_c2_cross_section_table

    original = synthetic_table()
    payload = {
        name: getattr(original, name)
        for name in (
            "wavelength_angstrom",
            "temperature_K",
            "cross_section",
            "partition_temperature_K",
            "partition_function",
            "source",
        )
    }
    payload["swan_cross_section"] = 0.4 * original.cross_section
    payload["swan_rotational_overlap_cross_section"] = np.roll(
        0.4 * original.cross_section, 7, axis=0
    )
    path = tmp_path / "dual-profile.npz"
    np.savez_compressed(path, **payload)
    restored = read_c2_cross_section_table(path)
    for name in payload:
        np.testing.assert_array_equal(getattr(restored, name), payload[name])
    selected = C2RotationalProfiles(restored).table
    np.testing.assert_array_equal(
        selected.cross_section,
        restored.cross_section
        - restored.swan_cross_section
        + restored.swan_rotational_overlap_cross_section,
    )


def test_non_swan_component_is_total_minus_swan():
    original = synthetic_table()
    both = replace(
        original,
        swan_cross_section=0.4 * original.cross_section,
        swan_rotational_overlap_cross_section=np.roll(0.4 * original.cross_section, 7, axis=0),
    )
    wave = np.linspace(4960, 5040, 4000)
    total = C2RotationalProfiles(both).cross_section(wave, [7000, 7000])
    swan = C2RotationalProfiles(both, component="swan").cross_section(wave, [7000, 7000])
    expected = replace(original, cross_section=0.6 * original.cross_section)
    np.testing.assert_allclose(
        total - swan,
        expected.cross_section_for_wavelength_temperature(wave, [7000, 7000]),
        rtol=1e-12, atol=1e-32,
    )


def test_swan_shift_is_blouin_dufour_and_rejects_negative_density():
    assert swan_density_shift_wavenumber([0.01])[0] == pytest.approx(16.131087874)
    with pytest.raises(ValueError):
        swan_density_shift_wavenumber([np.nan])
    with pytest.raises(ValueError):
        swan_density_shift_wavenumber([-1.0])
