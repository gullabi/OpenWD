"""Interface ML2 coefficients and their tangent, independent of atmospheric data files."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from wd_spectra._cool.convective_materials import MaterialCoefficients


@dataclass
class MaterialState:
    temperature: np.ndarray
    gas_pressure: np.ndarray
    mass_density: np.ndarray
    gravity: float = 1e8


def test_local_material_tangent_matches_independent_node_perturbations():
    logt = np.log(np.array([4000.0, 4500.0, 5500.0, 8000.0]))
    pressure = np.geomspace(1e6, 1e11, 4)

    def atmosphere(t):
        return MaterialState(
            t, pressure, 1e-7 * pressure / t * np.exp(0.02 * (np.log(t / 5000)) ** 2)
        )

    def thermo(a):
        t = a.temperature / 5000
        return SimpleNamespace(
            specific_heat_constant_pressure=1e8 * t ** 0.3,
            density_temperature_derivative=t ** -0.1,
            adiabatic_temperature_gradient=0.3 + 0.05 * np.sin(np.log(t)),
        )

    material = MaterialCoefficients(
        atmosphere, thermo, lambda a: 0.01 * (a.temperature / 5000) ** -2, 1.25
    )

    def coefficients(x):
        return material.assemble(*material.fields(x))

    # Simultaneous node slopes at fixed pressure, as the dense EOS supplies.
    h = 2e-4
    slopes = (material.fields(logt + h)[1] - material.fields(logt - h)[1]) / (2 * h)
    values, tangent = material.assemble(*material.fields(logt), slopes)
    h = 1e-5
    numerical = [
        np.column_stack(
            [
                (coefficients(logt + h * d)[i] - coefficients(logt - h * d)[i]) / (2 * h)
                for d in np.eye(4)
            ]
        )
        for i in range(3)
    ]
    for j, actual in zip(tangent, numerical):
        np.testing.assert_allclose(j, actual, rtol=3e-8, atol=1e-7)
