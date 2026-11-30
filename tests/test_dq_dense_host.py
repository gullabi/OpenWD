"""DQ-only bulk-EOS closure; no atmosphere iterations or new downloads."""

from dataclasses import replace
import numpy as np
import pytest

from wd_spectra import gray_helium_atmosphere
from wd_spectra.carbon_molecular import (
    C2CrossSectionTable,
    carbon_helium_lte_state,
    _reos_host_state,
)
from wd_spectra.constants import BOLTZMANN, HELIUM_MASS
from wd_spectra.dense_eos import read_helium_reos3_table
from wd_spectra.metals import read_stout_atomic_database
from wd_spectra.models.common import ModelData
from wd_spectra._dq.base import DQConfig, DQMaterial


@pytest.fixture(scope="module")
def inputs():
    data = ModelData.default()
    atomic = read_stout_atomic_database(data.stout, elements=("C",), maximum_charge=3)
    bulk = read_helium_reos3_table(data.helium_reos3)
    molecular = C2CrossSectionTable(
        np.array([3000.0, 5000.0, 10000.0]),
        np.array([1000.0, 100000.0]),
        np.ones((3, 2)) * 1e-18,
        np.array([1000.0, 100000.0]),
        np.array([500.0, 500000.0]),
    )
    seed = gray_helium_atmosphere(7000, 8, n_depth=8)
    seed = replace(
        seed,
        temperature=np.linspace(4500.0, 14000.0, 8),
        gas_pressure=np.geomspace(1e7, 1e12, 8),
    )
    return data, atomic, bulk, molecular, seed


@pytest.mark.parametrize("abundance", [-8.0, -5.0, -3.0])
def test_dense_host_preserves_charge_nuclei_and_total_pressure(inputs, abundance):
    _, atomic, bulk, molecular, seed = inputs
    a, c, c2 = carbon_helium_lte_state(
        seed, atomic, abundance, molecular, helium_reos3_table=bulk
    )
    he = a.helium_lte_state
    ions = c.ion_number_density["C"]
    np.testing.assert_allclose(
        ions.sum(axis=0) + 2 * c2, 10**abundance * he.helium_nuclei_density, rtol=1e-12
    )
    charge = (
        he.singly_ionized_he_density
        + 2 * he.doubly_ionized_he_density
        + (np.arange(len(ions))[:, None] * ions).sum(axis=0)
    )
    np.testing.assert_allclose(charge, a.electron_density, rtol=1e-9)
    p_host = np.asarray(a.metadata["dq_helium_host_pressure"])
    ne_host = np.asarray(a.metadata["dq_helium_host_electron_density"])
    p_total = (
        p_host
        + (ions.sum(axis=0) + c2 + a.electron_density - ne_host)
        * BOLTZMANN
        * a.temperature
    )
    np.testing.assert_allclose(p_total, a.gas_pressure, rtol=1e-10)
    rho, _, covered = bulk.evaluate(p_host, a.temperature)
    assert np.all(covered)
    np.testing.assert_allclose(he.helium_nuclei_density * HELIUM_MASS, rho, rtol=1e-12)
    repeated = carbon_helium_lte_state(
        a, atomic, abundance, molecular, helium_reos3_table=bulk
    )
    np.testing.assert_allclose(repeated[0].mass_density, a.mass_density, rtol=1e-12)
    np.testing.assert_allclose(repeated[2], c2, rtol=1e-12)


def test_dense_host_tends_to_tabulated_pure_helium(inputs):
    _, atomic, bulk, molecular, seed = inputs
    a, _, _ = carbon_helium_lte_state(
        seed, atomic, -12.0, molecular, helium_reos3_table=bulk
    )
    rho, _, _ = bulk.evaluate(seed.gas_pressure, seed.temperature)
    np.testing.assert_allclose(a.mass_density, rho, rtol=1e-9)


def test_dense_host_never_substitutes_an_out_of_domain_eos(inputs):
    _, _, bulk, _, _ = inputs
    with pytest.raises(ValueError, match="outside supplied EOS domain"):
        _reos_host_state(np.array([1.0]), np.array([1e12]), bulk)




def test_dense_material_uses_the_same_host_eos_for_convection(inputs):
    data, _, bulk, molecular, seed = inputs
    material = DQMaterial(DQConfig(), data, molecular)
    a = material.with_temperature(seed, seed.temperature)
    thermo = material.thermodynamics(a)
    table = material.helium_reos3
    assert table.interpolation == "ideal-excess"
    pressure = np.asarray(a.metadata["dq_helium_host_pressure"])
    _, cp, expansion, gradient, inside = table.thermodynamics(pressure, a.temperature)
    assert np.all(inside)
    np.testing.assert_array_equal(thermo.specific_heat_constant_pressure, cp)
    np.testing.assert_array_equal(thermo.adiabatic_temperature_gradient, gradient)
    # Independent check: centered differences of the same smooth interpolant.
    h = 1e-5
    hot = table.evaluate(pressure, a.temperature * np.exp(h))
    cold = table.evaluate(pressure, a.temperature * np.exp(-h))
    enthalpy = lambda r, u: u + pressure / r
    numeric_cp = (enthalpy(*hot[:2]) - enthalpy(*cold[:2])) / (
        a.temperature * (np.exp(h) - np.exp(-h)))
    np.testing.assert_allclose(cp, numeric_cp, rtol=1e-6)
    np.testing.assert_allclose(expansion, -(np.log(hot[0]) - np.log(cold[0])) / (2 * h), rtol=1e-6)
    assert np.all(thermo.specific_heat_constant_pressure > 0)


def test_dense_continuum_uses_updated_eos_and_same_structure_synthesis_path(inputs):
    """The released material evaluates the packaged correction on the closed state."""
    from wd_spectra.models.dq import DQConfig as PublicConfig
    from wd_spectra._dq.runtime import make_material
    data, _, _, _, seed = inputs
    seed = replace(seed, gas_pressure=np.geomspace(1e7, 1e10, seed.n_depth))
    material = make_material(PublicConfig(7000., 8., -5.), data)
    a = material.with_temperature(seed, seed.temperature)
    wave = np.array([4339., 6200.])
    calls = []
    evaluate = material.dense_continuum.correction
    def record(w, t, n):
        calls.append((np.array(t), np.array(n)))
        return evaluate(w, t, n)
    material.dense_continuum.correction = record
    structure = material.absorption(a, wave)
    material.spectrum(a, wave, 3)
    for t, n in calls:
        np.testing.assert_array_equal(t, a.temperature)
        np.testing.assert_array_equal(n, a.helium_lte_state.neutral_he_density)
    # Structure opacity, then the synthesis continuum; the synthesis line
    # opacity reuses the exact cached columns of the same state.
    assert len(calls) == 2
    changed = material.with_temperature(seed, a.temperature*1.01)
    trial = material.absorption(changed, wave)
    np.testing.assert_array_equal(calls[-1][0], changed.temperature)
    np.testing.assert_array_equal(calls[-1][1], changed.helium_lte_state.neutral_he_density)
    assert not np.array_equal(structure, trial)
    with pytest.raises(ValueError, match="outside supplied table"):
        material.absorption(a, np.array([800.]))
    zero = evaluate(wave, a.temperature, np.zeros(a.n_depth))
    np.testing.assert_array_equal(zero, 1.)


def test_invalid_dense_table_is_not_substituted(inputs, tmp_path):
    data, _, _, molecular, _ = inputs
    with pytest.raises(FileNotFoundError):
        DQMaterial(DQConfig(helium_dense_continuum_path=str(tmp_path/"missing.npz")), data, molecular)
