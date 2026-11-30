import numpy as np
import pytest

from wd_spectra.eos import (
    HELIUM_I_LOW_TERM_ENERGY,
    HELIUM_I_LOW_TERM_STATISTICAL_WEIGHT,
    HM_NEUTRAL_HYDROGEN_RADIUS_SCALE,
    charged_particle_hydrogen_occupation_probability,
    helium_occupation_probability,
    hydrogen_level_distribution,
    hydrogen_occupation_probability,
    hummer_mihalas_helium_lte,
    hummer_mihalas_helium_thermodynamics,
    hummer_mihalas_hydrogen_helium_lte,
    hummer_mihalas_hydrogen_helium_thermodynamics,
    hummer_mihalas_hydrogen_lte,
    hummer_mihalas_hydrogen_thermodynamics,
    HydrogenLTEState,
    hydrogen_saha_constant,
)
from wd_spectra.constants import BOLTZMANN, BOHR_RADIUS, HYDROGEN_MASS, PI
from wd_spectra.molecules import (
    molecular_hydrogen_dissociation_constant,
    molecular_hydrogen_ion_dissociation_constant,
)


def ideal_hydrogen_lte(temperature, gas_pressure):
    """Solve the ideal pure-hydrogen Saha equation at fixed gas pressure.

    The analytic pressure-form solution avoids a nonlinear root solve.  If
    ``x = n_p / (n_H + n_p)`` and ``N = P / kT``, then
    ``x**2 = S / (N + S)`` and ``n_nuclei = N / (1 + x)``.
    Inputs broadcast according to NumPy rules.
    """

    temperature, gas_pressure = np.broadcast_arrays(
        np.asarray(temperature, dtype=np.float64),
        np.asarray(gas_pressure, dtype=np.float64),
    )
    if np.any(~np.isfinite(gas_pressure)) or np.any(gas_pressure <= 0.0):
        raise ValueError("gas_pressure must contain finite positive values")

    saha = hydrogen_saha_constant(temperature)
    particle_density = gas_pressure / (BOLTZMANN * temperature)
    ionization_fraction = np.sqrt(saha / (particle_density + saha))
    nuclei_density = particle_density / (1.0 + ionization_fraction)
    proton_density = ionization_fraction * nuclei_density
    neutral_density = nuclei_density - proton_density

    return HydrogenLTEState(
        mass_density=np.asarray(HYDROGEN_MASS * nuclei_density),
        hydrogen_nuclei_density=np.asarray(nuclei_density),
        neutral_h_density=np.asarray(neutral_density),
        proton_density=np.asarray(proton_density),
        electron_density=np.asarray(proton_density),
        ionization_fraction=np.asarray(ionization_fraction),
    )


def test_hydrogen_eos_conserves_charge_particles_and_pressure():
    temperature = np.geomspace(4_000.0, 50_000.0, 30)
    pressure = np.geomspace(1.0e2, 1.0e10, 30)
    state = ideal_hydrogen_lte(temperature, pressure)

    np.testing.assert_allclose(state.electron_density, state.proton_density)
    np.testing.assert_allclose(
        state.neutral_h_density + state.proton_density,
        state.hydrogen_nuclei_density,
        rtol=2e-15,
    )
    reconstructed_pressure = (
        state.neutral_h_density + state.proton_density + state.electron_density
    ) * BOLTZMANN * temperature
    np.testing.assert_allclose(reconstructed_pressure, pressure, rtol=2e-15)


def test_ionization_increases_with_temperature_at_fixed_pressure():
    state = ideal_hydrogen_lte(
        np.array([5_000.0, 10_000.0, 20_000.0, 40_000.0]), 1.0e6
    )
    assert np.all(np.diff(state.ionization_fraction) > 0.0)
    assert state.ionization_fraction[0] < 1.0e-4
    assert state.ionization_fraction[-1] > 0.99


def test_hummer_mihalas_eos_uses_finite_partition_and_conserves_hydrogen():
    temperature = np.array([8_000.0, 12_000.0, 20_000.0])
    pressure = np.array([1.0e6, 3.0e6, 1.0e7])
    state = hummer_mihalas_hydrogen_lte(temperature, pressure)
    assert state.level_population_density is not None
    assert state.level_occupation_probability is not None
    assert state.internal_partition_function is not None
    np.testing.assert_allclose(
        np.sum(state.level_population_density, axis=-1),
        state.neutral_h_density,
        rtol=3.0e-15,
    )
    np.testing.assert_allclose(state.electron_density, state.proton_density)
    np.testing.assert_allclose(
        state.neutral_h_density + state.proton_density,
        state.hydrogen_nuclei_density,
        rtol=3.0e-15,
    )
    assert np.all(np.isfinite(state.internal_partition_function))
    assert np.all(state.internal_partition_function > 0.99)


def test_hummer_mihalas_pressure_includes_adopted_neutral_virial_term():
    temperature = np.array([6_000.0, 8_000.0, 12_000.0])
    pressure = np.array([1.0e8, 3.0e8, 1.0e9])
    state = hummer_mihalas_hydrogen_lte(temperature, pressure)
    assert state.level_population_density is not None
    level = np.arange(1, state.level_population_density.shape[-1] + 1)
    excluded_volume = (
        4.0
        / 3.0
        * PI
        * (
            HM_NEUTRAL_HYDROGEN_RADIUS_SCALE
            * BOHR_RADIUS
            * (level**2 + 1.0)
        )
        ** 3
    )
    fraction = state.level_population_density / state.neutral_h_density[:, None]
    mean_excluded_volume = np.sum(fraction * excluded_volume, axis=-1)
    reconstructed = BOLTZMANN * temperature * (
        state.neutral_h_density
        + state.proton_density
        + state.electron_density
        + 0.5 * state.neutral_h_density**2 * mean_excluded_volume
    )
    np.testing.assert_allclose(reconstructed, pressure, rtol=2.0e-10)


def test_molecular_hm_eos_conserves_charge_nuclei_and_pressure():
    temperature = np.array([3_500.0, 5_000.0, 8_000.0, 12_000.0])
    pressure = np.array([1.0e6, 1.0e7, 1.0e8, 1.0e8])
    state = hummer_mihalas_hydrogen_lte(
        temperature, pressure, include_molecules=True
    )
    assert state.molecular_hydrogen_density is not None
    assert state.molecular_hydrogen_ion_density is not None
    np.testing.assert_allclose(
        state.electron_density,
        state.proton_density + state.molecular_hydrogen_ion_density,
        rtol=2.0e-10,
    )
    np.testing.assert_allclose(
        state.neutral_h_density
        + state.proton_density
        + 2.0 * state.molecular_hydrogen_density
        + 2.0 * state.molecular_hydrogen_ion_density,
        state.hydrogen_nuclei_density,
        rtol=2.0e-10,
    )
    assert state.level_population_density is not None
    level = np.arange(1, state.level_population_density.shape[-1] + 1)
    excluded_volume = (
        4.0
        / 3.0
        * PI
        * (
            HM_NEUTRAL_HYDROGEN_RADIUS_SCALE
            * BOHR_RADIUS
            * (level**2 + 1.0)
        )
        ** 3
    )
    fraction = state.level_population_density / state.neutral_h_density[:, None]
    mean_excluded_volume = np.sum(fraction * excluded_volume, axis=-1)
    reconstructed = BOLTZMANN * temperature * (
        state.neutral_h_density
        + state.proton_density
        + state.electron_density
        + state.molecular_hydrogen_density
        + state.molecular_hydrogen_ion_density
        + 0.5 * state.neutral_h_density**2 * mean_excluded_volume
    )
    np.testing.assert_allclose(reconstructed, pressure, rtol=3.0e-9)
    assert state.internal_partition_function is not None
    np.testing.assert_allclose(
        state.proton_density
        * state.electron_density
        / state.neutral_h_density,
        hydrogen_saha_constant(temperature)
        / state.internal_partition_function,
        rtol=2.0e-9,
    )
    np.testing.assert_allclose(
        state.neutral_h_density**2 / state.molecular_hydrogen_density,
        molecular_hydrogen_dissociation_constant(
            temperature,
            atomic_internal_partition_function=state.internal_partition_function,
        ),
        rtol=2.0e-9,
    )
    np.testing.assert_allclose(
        state.neutral_h_density
        * state.proton_density
        / state.molecular_hydrogen_ion_density,
        molecular_hydrogen_ion_dissociation_constant(
            temperature,
            atomic_internal_partition_function=state.internal_partition_function,
        ),
        rtol=2.0e-9,
    )
    assert state.molecular_hydrogen_density[0] > state.neutral_h_density[0]
    assert state.molecular_hydrogen_density[-1] < state.neutral_h_density[-1]


def test_complex_cool_hydrogen_eos_conserves_charge_nuclei_and_pressure():
    temperature = np.array([4_000.0, 5_000.0, 6_000.0])
    pressure = np.array([1.0e8, 2.5e8, 5.0e8])
    state = hummer_mihalas_hydrogen_lte(
        temperature,
        pressure,
        include_molecules=True,
        include_negative_hydrogen=True,
        trihydrogen_ion_partition_model="neale-tennyson-1995",
    )
    assert state.molecular_hydrogen_density is not None
    assert state.molecular_hydrogen_ion_density is not None
    assert state.negative_hydrogen_density is not None
    assert state.trihydrogen_ion_density is not None
    np.testing.assert_allclose(
        state.electron_density + state.negative_hydrogen_density,
        state.proton_density
        + state.molecular_hydrogen_ion_density
        + state.trihydrogen_ion_density,
        rtol=3.0e-9,
    )
    np.testing.assert_allclose(
        state.neutral_h_density
        + state.proton_density
        + state.negative_hydrogen_density
        + 2.0 * state.molecular_hydrogen_density
        + 2.0 * state.molecular_hydrogen_ion_density
        + 3.0 * state.trihydrogen_ion_density,
        state.hydrogen_nuclei_density,
        rtol=3.0e-9,
    )
    assert state.level_population_density is not None
    level = np.arange(1, state.level_population_density.shape[-1] + 1)
    excluded_volume = (
        4.0
        / 3.0
        * PI
        * (
            HM_NEUTRAL_HYDROGEN_RADIUS_SCALE
            * BOHR_RADIUS
            * (level**2 + 1.0)
        )
        ** 3
    )
    fraction = state.level_population_density / state.neutral_h_density[:, None]
    mean_excluded_volume = np.sum(fraction * excluded_volume, axis=-1)
    particle_density = (
        state.neutral_h_density
        + state.proton_density
        + state.electron_density
        + state.negative_hydrogen_density
        + state.molecular_hydrogen_density
        + state.molecular_hydrogen_ion_density
        + state.trihydrogen_ion_density
        + 0.5 * state.neutral_h_density**2 * mean_excluded_volume
    )
    np.testing.assert_allclose(
        BOLTZMANN * temperature * particle_density,
        pressure,
        rtol=3.0e-9,
    )
    assert np.all(state.trihydrogen_ion_density > 0.0)


def test_molecular_equilibrium_constants_increase_with_temperature():
    temperature = np.array([3_000.0, 5_000.0, 8_000.0, 12_000.0])
    assert np.all(np.diff(molecular_hydrogen_dissociation_constant(temperature)) > 0.0)
    assert np.all(
        np.diff(molecular_hydrogen_ion_dissociation_constant(temperature)) > 0.0
    )


def test_hummer_mihalas_level_distribution_dissolves_high_states_smoothly():
    distribution = hydrogen_level_distribution(
        1.0e19, 1.0e17, 8_000.0, maximum_level=30
    )
    probability = distribution.occupation_probability
    assert np.all(np.diff(probability) <= 0.0)
    assert probability[0] > 0.99
    assert probability[-1] < 1.0e-20
    np.testing.assert_allclose(
        np.sum(distribution.population_fraction), 1.0, rtol=1.0e-15
    )


def test_neutral_occupation_uses_configured_hard_sphere_radius():
    neutral_density = 3.0e18
    level = np.array([1.0, 3.0, 6.0])
    probability = hydrogen_occupation_probability(
        neutral_density,
        0.0,
        6_000.0,
        level,
    )
    excluded_volume = (
        4.0
        / 3.0
        * PI
        * (
            HM_NEUTRAL_HYDROGEN_RADIUS_SCALE
            * BOHR_RADIUS
            * (level**2 + 1.0)
        )
        ** 3
    )
    np.testing.assert_allclose(
        probability,
        np.exp(-neutral_density * excluded_volume),
        rtol=2.0e-15,
    )


def test_qmhd_correlations_increase_high_level_survival():
    level = np.array([1.0, 3.0, 6.0, 10.0])
    holtsmark = charged_particle_hydrogen_occupation_probability(
        1.0e17, level
    )
    correlated = charged_particle_hydrogen_occupation_probability(
        1.0e17, level, 10_000.0
    )
    assert np.all(correlated >= holtsmark)
    assert correlated[-1] > 2.0 * holtsmark[-1]
    np.testing.assert_allclose(correlated[0], holtsmark[0], rtol=2.0e-8)


@pytest.mark.parametrize("ionic_charge", [1.0, 2.0, 6.0])
@pytest.mark.parametrize("temperature", [None, 10_000.0, 60_000.0])
def test_qmhd_hydrogenic_charge_scaling_matches_tlusty_wn(
    ionic_charge, temperature
):
    # TLUSTY reference manual II (2017), eqs. 107--108, with BERGFC=1.
    # Use its independently tabulated prefactor, not the implementation's
    # physical-constant expression. TLUSTY 200 hardcoded the now-obsolete
    # factor of two; it is NOT the undoubled reference convention.
    density = np.geomspace(1e12, 1e20, 9)[:, None]
    level = np.array([1., 3., 8., 10., 11., 20.])[None, :]
    correction = np.where(level <= 3, 1., 16 * level / (3 * (level + 1)**2))
    beta = 8.59e14 * ionic_charge**3 * density**(-2/3) * correction / level**4
    a = 0. if temperature is None else np.minimum(
        0.09 * density**(1/6) / np.sqrt(temperature), 0.8
    )
    x = (1 + a)**3.15
    f = 0.1402 * (x + 4 * (ionic_charge - 1) * a**3) * beta**3 / (
        1 + 0.1285 * x * beta**1.5
    )
    expected = f / (1 + f)
    actual = charged_particle_hydrogen_occupation_probability(
        density, level, temperature, ionic_charge=ionic_charge
    )
    # Our modern constants give 8.580024e14 rather than the rounded 8.59e14;
    # the largest propagated relative difference is 0.35% in the beta**3 limit.
    np.testing.assert_allclose(actual, expected, rtol=0.004, atol=0.)


def test_hummer_mihalas_thermodynamics_is_physical():
    result = hummer_mihalas_hydrogen_thermodynamics(
        np.array([8_000.0, 12_000.0, 20_000.0]),
        np.array([1.0e6, 3.0e6, 1.0e7]),
    )
    assert np.all(result.specific_heat_constant_pressure > 0.0)
    assert np.all(result.density_temperature_derivative > 0.0)
    assert np.all(result.adiabatic_temperature_gradient > 0.0)
    assert np.all(result.adiabatic_temperature_gradient < 0.4)


def test_molecular_hm_thermodynamics_is_physical():
    result = hummer_mihalas_hydrogen_thermodynamics(
        np.array([3_500.0, 5_000.0, 8_000.0]),
        np.array([1.0e6, 1.0e7, 1.0e8]),
        include_molecules=True,
    )
    assert np.all(result.specific_heat_constant_pressure > 0.0)
    assert np.all(result.density_temperature_derivative > 0.0)
    assert np.all(result.adiabatic_temperature_gradient > 0.0)
    assert np.all(result.adiabatic_temperature_gradient < 0.4)


def test_helium_eos_conserves_nuclei_charge_and_pressure():
    temperature = np.geomspace(8_000.0, 80_000.0, 16)
    pressure = np.geomspace(1.0e4, 1.0e10, 16)
    state = hummer_mihalas_helium_lte(temperature, pressure)
    np.testing.assert_allclose(
        state.neutral_he_density
        + state.singly_ionized_he_density
        + state.doubly_ionized_he_density,
        state.helium_nuclei_density,
        rtol=3.0e-14,
    )
    np.testing.assert_allclose(
        state.electron_density,
        state.singly_ionized_he_density + 2.0 * state.doubly_ionized_he_density,
        rtol=3.0e-14,
    )
    reconstructed_pressure = BOLTZMANN * temperature * (
        state.helium_nuclei_density + state.electron_density
    )
    np.testing.assert_allclose(reconstructed_pressure, pressure, rtol=3.0e-14)


def test_helium_n2_term_populations_follow_hm_boltzmann_distribution():
    temperature = np.array([12_000.0, 20_000.0, 35_000.0])
    state = hummer_mihalas_helium_lte(temperature, 1.0e7)
    expected_fraction = (
        HELIUM_I_LOW_TERM_STATISTICAL_WEIGHT
        * state.neutral_level_occupation_probability
        * np.exp(
            -HELIUM_I_LOW_TERM_ENERGY
            / (BOLTZMANN * temperature[:, np.newaxis])
        )
        / state.neutral_partition_function[:, np.newaxis]
    )
    np.testing.assert_allclose(
        state.neutral_level_population_density
        / state.neutral_he_density[:, np.newaxis],
        expected_fraction,
        rtol=2.0e-15,
    )
    assert np.all(np.diff(state.neutral_level_population_density[:, 3]) > 0.0)


def test_neutral_helium_perturbations_dissolve_rydberg_levels_first():
    levels = np.array([1.0, 2.0, 5.0, 10.0])
    probability = helium_occupation_probability(
        1.0e20, 1.0e16, 12_000.0, levels
    )
    assert np.all(np.diff(probability) <= 0.0)
    assert probability[0] > 0.99
    assert probability[-1] < 2.0e-4


def test_helium_thermodynamics_is_physical():
    result = hummer_mihalas_helium_thermodynamics(
        np.array([12_000.0, 20_000.0, 35_000.0]),
        np.array([1.0e6, 1.0e7, 1.0e8]),
    )
    assert np.all(result.specific_heat_constant_pressure > 0.0)
    assert np.all(result.density_temperature_derivative > 0.0)
    assert np.all(result.adiabatic_temperature_gradient > 0.0)
    assert np.all(result.adiabatic_temperature_gradient < 0.4)


def test_mixed_hydrogen_helium_eos_conserves_pressure_nuclei_and_charge():
    temperature = np.array([10_000.0, 20_000.0, 40_000.0])
    pressure = np.array([1.0e6, 1.0e7, 1.0e8])
    state = hummer_mihalas_hydrogen_helium_lte(
        temperature, pressure, -2.0
    )
    hydrogen = state.hydrogen_lte_state
    helium = state.helium_lte_state
    # HeH+ (default) holds one H and one He nucleus, one charge, one particle.
    hydride = state.helium_hydride_ion_density
    assert hydride is not None
    np.testing.assert_allclose(
        state.hydrogen_nuclei_density / state.helium_nuclei_density,
        1.0e-2,
        rtol=2.0e-14,
    )
    np.testing.assert_allclose(
        hydrogen.neutral_h_density + hydrogen.proton_density + hydride,
        state.hydrogen_nuclei_density,
        rtol=2.0e-14,
    )
    np.testing.assert_allclose(
        helium.neutral_he_density
        + helium.singly_ionized_he_density
        + helium.doubly_ionized_he_density
        + hydride,
        state.helium_nuclei_density,
        rtol=2.0e-14,
    )
    np.testing.assert_allclose(
        state.electron_density,
        hydrogen.proton_density
        + hydride
        + helium.singly_ionized_he_density
        + 2.0 * helium.doubly_ionized_he_density,
        rtol=2.0e-11,
    )
    reconstructed_pressure = BOLTZMANN * temperature * (
        state.hydrogen_nuclei_density
        + state.helium_nuclei_density
        - hydride
        + state.electron_density
    )
    np.testing.assert_allclose(reconstructed_pressure, pressure, rtol=2.0e-14)
    np.testing.assert_allclose(
        np.sum(hydrogen.level_population_density, axis=-1),
        hydrogen.neutral_h_density,
        rtol=3.0e-14,
    )


def test_mixed_eos_approaches_pure_composition_limits():
    temperature = np.array([20_000.0])
    pressure = np.array([1.0e4])
    mixed_he = hummer_mihalas_hydrogen_helium_lte(
        temperature, pressure, -14.0
    )
    pure_he = hummer_mihalas_helium_lte(
        temperature, pressure, correlated_microfields=True
    )
    np.testing.assert_allclose(
        mixed_he.mass_density, pure_he.mass_density, rtol=2.0e-12
    )
    np.testing.assert_allclose(
        mixed_he.electron_density, pure_he.electron_density, rtol=2.0e-11
    )

    mixed_h = hummer_mihalas_hydrogen_helium_lte(
        temperature,
        pressure,
        14.0,
        hydrogen_neutral_radius_scale=HM_NEUTRAL_HYDROGEN_RADIUS_SCALE,
        correlated_microfields=False,
    )
    pure_h = hummer_mihalas_hydrogen_lte(
        temperature, pressure, correlated_microfields=False
    )
    np.testing.assert_allclose(
        mixed_h.mass_density, pure_h.mass_density, rtol=2.0e-10
    )
    np.testing.assert_allclose(
        mixed_h.electron_density, pure_h.electron_density, rtol=2.0e-10
    )


def test_mixed_hydrogen_helium_thermodynamics_is_physical():
    result = hummer_mihalas_hydrogen_helium_thermodynamics(
        np.array([12_000.0, 20_000.0, 35_000.0]),
        np.array([1.0e6, 1.0e7, 1.0e8]),
        -2.0,
    )
    assert np.all(result.specific_heat_constant_pressure > 0.0)
    assert np.all(result.density_temperature_derivative > 0.0)
    assert np.all(result.adiabatic_temperature_gradient > 0.0)
    assert np.all(result.adiabatic_temperature_gradient < 0.4)


@pytest.mark.parametrize("temperature, pressure", [(0.0, 1.0), (1.0, 0.0)])
def test_eos_rejects_nonphysical_inputs(temperature, pressure):
    with pytest.raises(ValueError):
        ideal_hydrogen_lte(temperature, pressure)


@pytest.mark.parametrize("reverse", [False, True])
def test_molecular_pressure_roots_keep_converged_layers(reverse):
    # Two layers from a cold 2500 K, log g=9 DA. One root converges
    # before the other; batching them must not spoil pressure closure.
    from wd_spectra.eos import _molecular_hydrogen_pressure_root

    values = [
        [3.8324330711372084e20, 5.209133566147359e21],
        [4.317559849657968e-50, 1.0296450594180168e-22],
        [21.67841319081083, 21880475055.39695],
        [5526637476.821451, 1207442975292390.0],
        [6.207146666503929e-25, 6.207146666503929e-25],
        [91170790982.61948, 1.0676052164784168e16],
        [4.345032134490535e16, 2.8925678995721544e18],
        [52.351846167555934, 29290693163.13835],
    ]
    arrays = [np.array(v)[::-1] if reverse else np.array(v) for v in values]
    result = _molecular_hydrogen_pressure_root(*arrays)
    reconstructed = sum(result) + 0.5 * result[0] ** 2 * arrays[4]
    np.testing.assert_allclose(reconstructed, arrays[0], rtol=2.0e-13)
    for layer in range(2):
        single = _molecular_hydrogen_pressure_root(
            *(value[layer] for value in arrays)
        )
        for batched, scalar in zip(result, single):
            np.testing.assert_allclose(batched[layer], scalar, rtol=2.0e-13)
