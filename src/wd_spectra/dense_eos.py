"""Tabulated dense-fluid equations of state.

The helium table distributed with Becker et al. (2014) gives mass density,
temperature, pressure, and specific internal energy.  Atmosphere calculations
most naturally require the inverse relation ``rho(P, T)``.  This module keeps
that interpolation separate from the chemical-picture ionization solver: the
tabulated EOS supplies the bulk density and caloric quantities, while the
level populations are solved at the resulting helium-nucleus density.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

from .constants import BOLTZMANN, HELIUM_MASS


FloatArray = NDArray[np.float64]
BOLTZMANN_ERG_K = 1.380649e-16
HELIUM_ATOM_MASS_G = 6.6464731e-24
# log-pressure rows of the smooth representation (0.03 dex over the table)
_SMOOTH_PRESSURE_ROWS = 600
GPA_TO_DYNE_CM2 = 1.0e10
KJ_G_TO_ERG_G = 1.0e10
HELIUM_REOS3_URL = "https://cdsarc.cds.unistra.fr/ftp/J/ApJS/215/21/table3.dat"
HELIUM_REOS3_SHA256 = (
    "f67c76b03df5be453f4bb96f57c9cf822f997a83114d551c313208aecbd745a1"
)


def _pchip_slope(left, right, h_left, h_right):
    """Fritsch-Carlson weighted-harmonic node slope (zero at extrema)."""

    w1, w2 = 2 * h_right + h_left, h_right + 2 * h_left
    same = left * right > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (w1 + w2) / (w1 / left + w2 / right)
    return np.where(same, slope, 0.0)


@dataclass(frozen=True)
class HeliumREOS3Table:
    """Inverse ``(P,T)`` representation of the He-REOS.3 table.

    The table's isotherms are far apart where cool atmospheres live (3000,
    6000, 10000, 20000 K).  Interpolating log(rho) and u linearly in log(T)
    makes (dln rho/dln T)_P, c_P and nabla_ad piecewise constant in T, with
    ~30 % jumps at every isotherm, which leaves the convective flux
    discontinuous and stalls Newton iterations.  Only the departures from the
    ideal monatomic gas are therefore interpolated, smoothly: the
    compressibility log Z = log(P m_He / rho k T) and the excess energy
    u - 3kT/2m_He, by PCHIP along each isotherm in log P (onto a 0.03-dex
    grid) and by PCHIP across the isotherms in log T.  The ideal-gas
    temperature dependence stays exact and all first derivatives are
    continuous.  Requests outside the pressure/temperature support are
    reported through ``inside_domain`` so a caller can retain its dilute-gas
    EOS rather than extrapolating the dense table.

    ``interpolation`` selects that default (``"smooth"``) or one of two
    alternatives. ``"ideal-excess"`` interpolates the same excess quantities,
    ``ln(rho/rho_ideal)`` and ``u - 3kT/(2 m_He)``, with PCHIP along each
    isotherm in ``log(P)`` and a monotone C1 cubic Hermite across isotherms in
    ``log(T)``, continues the dilute endpoint below the lowest tabulated
    density, and provides analytic c_P, Q and nabla_ad (``thermodynamics``);
    DQ atmospheres use it. ``"log-linear"`` is the historical interpolant,
    kept for comparison. ``"hm-excess"`` (helium hosts of DZ atmospheres)
    supplies only the table's non-ideal excess over the Hummer--Mihalas EOS;
    see :meth:`hm_excess`.
    """

    temperature_grid: FloatArray
    density_by_temperature: tuple[FloatArray, ...]
    pressure_by_temperature: tuple[FloatArray, ...]
    internal_energy_by_temperature: tuple[FloatArray, ...]
    source: str = "Becker et al. (2014) He-REOS.3, VizieR J/ApJS/215/21 table 3"
    interpolation: str = "smooth"

    def __post_init__(self) -> None:
        if self.interpolation not in ("smooth", "ideal-excess", "log-linear", "hm-excess"):
            raise ValueError(
                "REOS interpolation must be 'smooth', 'ideal-excess', 'log-linear' or 'hm-excess'"
            )
        temperature = np.asarray(self.temperature_grid, dtype=np.float64)
        if temperature.ndim != 1 or temperature.size < 2:
            raise ValueError("REOS temperature grid must be one-dimensional")
        if np.any(~np.isfinite(temperature)) or np.any(np.diff(temperature) <= 0.0):
            raise ValueError("REOS temperatures must be finite and increasing")
        if not (
            len(self.density_by_temperature)
            == len(self.pressure_by_temperature)
            == len(self.internal_energy_by_temperature)
            == temperature.size
        ):
            raise ValueError("REOS isotherm arrays do not match temperature grid")
        for density, pressure, energy in zip(
            self.density_by_temperature,
            self.pressure_by_temperature,
            self.internal_energy_by_temperature,
        ):
            density = np.asarray(density, dtype=np.float64)
            pressure = np.asarray(pressure, dtype=np.float64)
            energy = np.asarray(energy, dtype=np.float64)
            if density.ndim != 1 or density.size < 2:
                raise ValueError("each REOS isotherm must have at least two points")
            if density.shape != pressure.shape or density.shape != energy.shape:
                raise ValueError("REOS density, pressure, and energy shapes differ")
            if (
                np.any(~np.isfinite(density))
                or np.any(~np.isfinite(pressure))
                or np.any(~np.isfinite(energy))
                or np.any(density <= 0.0)
                or np.any(pressure <= 0.0)
                or np.any(np.diff(density) <= 0.0)
                or np.any(np.diff(pressure) <= 0.0)
            ):
                raise ValueError("REOS isotherms must be finite, positive, and monotone")

    def _smooth_representation(self):
        cached = getattr(self, "_smooth_cache", None)
        if cached is not None:
            return cached
        from scipy.interpolate import PchipInterpolator

        log_t = np.log(np.asarray(self.temperature_grid, dtype=np.float64))
        log_p_isotherms = [np.log(np.asarray(p, dtype=np.float64)) for p in self.pressure_by_temperature]
        rows = np.linspace(min(lp[0] for lp in log_p_isotherms),
                           max(lp[-1] for lp in log_p_isotherms), _SMOOTH_PRESSURE_ROWS)
        log_z = np.full((rows.size, log_t.size), np.nan)
        excess = np.full((rows.size, log_t.size), np.nan)
        for k, (temperature, density, pressure, energy) in enumerate(zip(
            self.temperature_grid, self.density_by_temperature,
            self.pressure_by_temperature, self.internal_energy_by_temperature,
        )):
            lp = log_p_isotherms[k]
            z = np.log(np.asarray(pressure) * HELIUM_ATOM_MASS_G
                       / (np.asarray(density) * BOLTZMANN_ERG_K * temperature))
            u_ex = (np.asarray(energy) * KJ_G_TO_ERG_G
                    - 1.5 * BOLTZMANN_ERG_K * temperature / HELIUM_ATOM_MASS_G)
            inside = (rows >= lp[0]) & (rows <= lp[-1])
            log_z[inside, k] = PchipInterpolator(lp, z)(rows[inside])
            excess[inside, k] = PchipInterpolator(lp, u_ex)(rows[inside])
        slope_z = np.full_like(log_z, np.nan)
        slope_u = np.full_like(excess, np.nan)
        for r in range(rows.size):
            valid = np.isfinite(log_z[r])
            if valid.sum() >= 2:
                slope_z[r, valid] = PchipInterpolator(log_t[valid], log_z[r, valid]).derivative()(log_t[valid])
                slope_u[r, valid] = PchipInterpolator(log_t[valid], excess[r, valid]).derivative()(log_t[valid])
        cached = (rows, log_t, log_z, slope_z, excess, slope_u)
        object.__setattr__(self, "_smooth_cache", cached)
        return cached

    def hm_excess(
        self,
        gas_pressure: ArrayLike,
        temperature: ArrayLike,
        *,
        maximum_level: int,
        neutral_radius_scale: float,
        correlated_microfields: bool,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Non-ideal excess of the table over the Hummer--Mihalas (HM) EOS.

        Returns ``(phi_p, phi_t, phi_tt, phi_pt)`` with the dimensionless
        excess Gibbs potential ``phi = G_ex/(R T)`` (``R = k/m_He``) and its
        derivatives in ln P and ln T. With ``Z = P m_He/(rho k T)``, the
        excess compressibility is ``Z_ex = phi_p``, the excess enthalpy is
        ``-R T phi_t`` and the excess heat capacity ``-R (phi_t + phi_tt)``.

        The potential is built on the neutral isotherms (T <= 20000 K) from
        the table's own density relative to the HM EOS at the same level
        cutoff and microfields, integrated along each isotherm from the dilute
        end. It is nearly a power law ``T**-a`` at fixed P, so the residual
        ``g = phi T**a`` is splined in ln T, and all thermodynamic derivatives
        follow from one C3 potential. The table's isotherm energies are not
        used, because at 20000 K they carry the two EOSs' different ionization
        balance. The excess is the interaction of neutral helium: for
        T > 20000 K it continues ``g`` from 20000 K times the HM neutral
        fraction squared, so HM supplies the ionization and the excess
        vanishes where helium ionizes and in the dilute gas
        (``P <= 1e4 dyn/cm^2``), without any switch at evaluation.
        """

        pressure, temp = np.broadcast_arrays(
            np.asarray(gas_pressure, dtype=np.float64),
            np.asarray(temperature, dtype=np.float64),
        )
        shape = pressure.shape
        splines = self._hm_excess_splines(
            maximum_level=maximum_level,
            neutral_radius_scale=neutral_radius_scale,
            correlated_microfields=correlated_microfields,
        )
        _, phi_p, phi_t, phi_tt, phi_pt = splines.evaluate(
            np.log(pressure.ravel()), np.log(temp.ravel())
        )
        return (
            phi_p.reshape(shape), phi_t.reshape(shape), phi_tt.reshape(shape),
            phi_pt.reshape(shape),
        )

    def _hm_excess_splines(
        self, *, maximum_level, neutral_radius_scale, correlated_microfields
    ) -> "_HMExcessSplines":
        cache = self.__dict__.get("_hm_excess_cache")
        key = (maximum_level, neutral_radius_scale, correlated_microfields)
        if cache is not None and key in cache:
            return cache[key]
        # Imported here: the HM EOS module imports this one.
        from scipy.interpolate import CubicSpline
        from .eos import _hummer_mihalas_helium_specific_enthalpy

        options = dict(
            maximum_level=maximum_level,
            neutral_radius_scale=neutral_radius_scale,
            correlated_microfields=correlated_microfields,
        )
        gas_constant = BOLTZMANN / HELIUM_MASS
        lnp = np.arange(
            _HM_EXCESS_LOG_PRESSURE[0],
            _HM_EXCESS_LOG_PRESSURE[1] + 0.5 * _HM_EXCESS_PRESSURE_STEP,
            _HM_EXCESS_PRESSURE_STEP,
        )
        pressure = np.exp(lnp)

        def hm_state(t):
            return _hummer_mihalas_helium_specific_enthalpy(
                np.full(lnp.size, t), pressure, **options
            )[1]

        edge = np.clip(
            (lnp - _HM_EXCESS_LOG_PRESSURE[0])
            / (_HM_EXCESS_FULL_LOG_PRESSURE - _HM_EXCESS_LOG_PRESSURE[0]),
            0.0, 1.0,
        )
        edge = edge**3 * (10.0 - 15.0 * edge + 6.0 * edge**2)
        exponent = _HM_EXCESS_POWER
        low, middle, high = _HM_EXCESS_TEMPERATURE_RANGE
        nodes, phi = [], []
        for k, t in enumerate(self.temperature_grid):
            if not low <= t <= middle:
                continue
            log_pressure = np.log(self.pressure_by_temperature[k])
            if log_pressure[0] > lnp[0] or log_pressure[-1] < lnp[-1]:
                raise ValueError("REOS isotherm does not cover the excess pressure range")
            log_density = PchipInterpolator(
                log_pressure, np.log(self.density_by_temperature[k])
            )(lnp)
            state = hm_state(t)
            z_hm = pressure / (state.mass_density * gas_constant * t)
            z_table = pressure / (np.exp(log_density) * gas_constant * t)
            weight = _hm_excess_weight(np.asarray(state.mean_ion_charge)) * edge
            phi.append(CubicSpline(lnp, weight * (z_table - z_hm)).antiderivative())
            nodes.append(t)
        nodes = np.asarray(nodes)
        tau = nodes / 1.0e4
        values = np.array([spline(lnp) for spline in phi])
        # g = phi T**a (T in 1e4 K) is smooth in ln T: natural spline, whose
        # end value (20000 K) continues as a constant to hotter nodes.
        residual = values * tau[:, None] ** exponent
        slopes_g = CubicSpline(np.log(nodes), residual, bc_type="natural")(
            np.log(nodes), 1
        )
        slopes = tau[:, None] ** (-exponent) * (slopes_g - exponent * residual)
        log_nodes = list(np.log(nodes))
        phi_list = [CubicSpline(lnp, v) for v in values]
        slope_list = [s for s in slopes]
        g_top = residual[-1]
        for t in _HM_EXCESS_HOT_NODES:
            if not middle < t <= high:
                continue
            def neutral_squared(temp):
                state = hm_state(temp)
                return (
                    np.asarray(state.neutral_he_density) / np.asarray(state.helium_nuclei_density)
                ) ** 2
            delta = 1.0e-3
            factor = neutral_squared(t)
            factor_slope = (
                neutral_squared(t * np.exp(delta)) - neutral_squared(t * np.exp(-delta))
            ) / (2.0 * delta)
            base = g_top * (t / 1.0e4) ** (-exponent)
            log_nodes.append(np.log(t))
            phi_list.append(CubicSpline(lnp, base * factor))
            slope_list.append(base * (factor_slope - exponent * factor))
        value_rows = np.array([spline(lnp) for spline in phi_list])
        slope_rows = np.array(slope_list)
        curvature = _quintic_node_curvature(np.array(log_nodes), value_rows, slope_rows)
        result = _HMExcessSplines(
            np.array(log_nodes),
            tuple(phi_list),
            tuple(CubicSpline(lnp, row) for row in slope_rows),
            tuple(CubicSpline(lnp, row) for row in curvature),
        )
        if cache is None:
            cache = {}
            object.__setattr__(self, "_hm_excess_cache", cache)
        cache[key] = result
        return result

    def _at_isotherm(
        self,
        index: int,
        log_pressure: FloatArray,
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        pressure = self.pressure_by_temperature[index]
        density = self.density_by_temperature[index]
        energy = self.internal_energy_by_temperature[index]
        log_grid_pressure = np.log(pressure)
        inside = (
            (log_pressure >= log_grid_pressure[0])
            & (log_pressure <= log_grid_pressure[-1])
        )
        clipped = np.clip(log_pressure, log_grid_pressure[0], log_grid_pressure[-1])
        return (
            np.interp(clipped, log_grid_pressure, np.log(density)),
            np.interp(clipped, log_grid_pressure, energy),
            inside,
        )

    def evaluate(
        self,
        gas_pressure: ArrayLike,
        temperature: ArrayLike,
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Return density [g cm^-3], internal energy [erg g^-1], and domain mask.

        Smooth (C1) representation; see the class docstring.
        """

        pressure, temp = np.broadcast_arrays(
            np.asarray(gas_pressure, dtype=np.float64),
            np.asarray(temperature, dtype=np.float64),
        )
        if (
            np.any(~np.isfinite(pressure))
            or np.any(pressure <= 0.0)
            or np.any(~np.isfinite(temp))
            or np.any(temp <= 0.0)
        ):
            raise ValueError("pressure and temperature must be finite and positive")
        shape = pressure.shape
        if self.interpolation == "log-linear":
            return self._evaluate_linear(pressure, temp)
        if self.interpolation == "ideal-excess":
            flat_pressure, flat_temperature = pressure.ravel(), temp.ravel()
            phi, psi, _, _, inside = self._excess(np.log(flat_pressure), np.log(flat_temperature))
            density = flat_pressure * HELIUM_MASS / (BOLTZMANN * flat_temperature) * np.exp(phi)
            energy = 1.5 * BOLTZMANN * flat_temperature / HELIUM_MASS + psi
            return density.reshape(shape), energy.reshape(shape), inside.reshape(shape)
        rows, log_t, log_z, slope_z, excess, slope_u = self._smooth_representation()
        lp = np.log(pressure.ravel())
        lt = np.log(temp.ravel())
        j = np.clip(np.searchsorted(rows, lp) - 1, 0, rows.size - 2)
        wp = np.clip((lp - rows[j]) / (rows[j + 1] - rows[j]), 0.0, 1.0)
        k = np.clip(np.searchsorted(log_t, lt) - 1, 0, log_t.size - 2)
        h = log_t[k + 1] - log_t[k]
        t = np.clip((lt - log_t[k]) / h, 0.0, 1.0)
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2

        at_lower, at_upper = t <= 1.0e-14, t >= 1.0 - 1.0e-14

        def hermite(values, slopes, row):
            # A request on an isotherm needs only that isotherm, as in the
            # linear table (its neighbour may not cover this pressure).
            v0, v1 = values[row, k], values[row, k + 1]
            d0, d1 = slopes[row, k], slopes[row, k + 1]
            cubic = h00 * v0 + h10 * h * d0 + h01 * v1 + h11 * h * d1
            return np.where(at_lower, v0, np.where(at_upper, v1, cubic))

        def blend(values, slopes):
            lower, upper = hermite(values, slopes, j), hermite(values, slopes, j + 1)
            mixed = (1 - wp) * lower + wp * upper
            return np.where(wp <= 1.0e-12, lower, np.where(wp >= 1.0 - 1.0e-12, upper, mixed))

        z = blend(log_z, slope_z)
        u_ex = blend(excess, slope_u)
        inside = (
            (lp >= rows[0]) & (lp <= rows[-1])
            & (lt >= log_t[0]) & (lt <= log_t[-1])
            & np.isfinite(z) & np.isfinite(u_ex)
        )
        flat_t = temp.ravel()
        density = np.where(
            inside,
            pressure.ravel() * HELIUM_ATOM_MASS_G
            / (np.exp(np.where(inside, z, 0.0)) * BOLTZMANN_ERG_K * flat_t),
            np.nan,
        )
        energy = np.where(
            inside, u_ex + 1.5 * BOLTZMANN_ERG_K * flat_t / HELIUM_ATOM_MASS_G, np.nan
        )
        # Outside the support the caller keeps its dilute EOS; return the
        # linear-table values there only so the arrays stay finite.
        if not np.all(inside):
            lin_density, lin_energy, _ = self._evaluate_linear(pressure, temp)
            density = np.where(inside, density, lin_density.ravel())
            energy = np.where(inside, energy, lin_energy.ravel())
        return density.reshape(shape), energy.reshape(shape), inside.reshape(shape)

    def _evaluate_linear(
        self,
        gas_pressure: ArrayLike,
        temperature: ArrayLike,
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Original linear-in-log interpolation (kept for comparison/fallback)."""

        pressure, temp = np.broadcast_arrays(
            np.asarray(gas_pressure, dtype=np.float64),
            np.asarray(temperature, dtype=np.float64),
        )
        if (
            np.any(~np.isfinite(pressure))
            or np.any(pressure <= 0.0)
            or np.any(~np.isfinite(temp))
            or np.any(temp <= 0.0)
        ):
            raise ValueError("pressure and temperature must be finite and positive")
        shape = pressure.shape
        flat_pressure = pressure.ravel()
        flat_temperature = temp.ravel()
        log_pressure = np.log(flat_pressure)
        log_temperature = np.log(flat_temperature)
        log_grid_temperature = np.log(self.temperature_grid)
        upper = np.searchsorted(log_grid_temperature, log_temperature, side="right")
        upper = np.clip(upper, 1, self.temperature_grid.size - 1)
        lower = upper - 1
        temperature_weight = (
            (log_temperature - log_grid_temperature[lower])
            / (log_grid_temperature[upper] - log_grid_temperature[lower])
        )
        result_log_density = np.empty_like(flat_pressure)
        result_energy = np.empty_like(flat_pressure)
        inside = (
            (flat_temperature >= self.temperature_grid[0])
            & (flat_temperature <= self.temperature_grid[-1])
        )
        for lower_index in np.unique(lower):
            selected = lower == lower_index
            upper_index = lower_index + 1
            lower_density, lower_energy, lower_inside = self._at_isotherm(
                int(lower_index), log_pressure[selected]
            )
            upper_density, upper_energy, upper_inside = self._at_isotherm(
                int(upper_index), log_pressure[selected]
            )
            weight = temperature_weight[selected]
            result_log_density[selected] = (
                (1.0 - weight) * lower_density + weight * upper_density
            )
            result_energy[selected] = (
                (1.0 - weight) * lower_energy + weight * upper_energy
            )
            local_inside = lower_inside & upper_inside
            local_inside = np.where(weight <= 1.0e-14, lower_inside, local_inside)
            local_inside = np.where(weight >= 1.0 - 1.0e-14, upper_inside, local_inside)
            inside[selected] &= local_inside
        return (
            np.exp(result_log_density).reshape(shape),
            (result_energy * KJ_G_TO_ERG_G).reshape(shape),
            inside.reshape(shape),
        )


    def with_interpolation(self, interpolation: str) -> "HeliumREOS3Table":
        return replace(self, interpolation=interpolation)

    def _excess_isotherms(self):
        cached = self.__dict__.get("_excess_cache")
        if cached is None:
            cached = []
            for temperature, density, pressure, energy in zip(
                self.temperature_grid,
                self.density_by_temperature,
                self.pressure_by_temperature,
                self.internal_energy_by_temperature,
            ):
                log_pressure = np.log(pressure)
                ideal_log_density = np.log(
                    pressure * HELIUM_MASS / (BOLTZMANN * temperature)
                )
                ideal_energy = 1.5 * BOLTZMANN * temperature / HELIUM_MASS
                cached.append((
                    log_pressure[0],
                    log_pressure[-1],
                    PchipInterpolator(log_pressure, np.log(density) - ideal_log_density),
                    PchipInterpolator(
                        log_pressure, np.asarray(energy) * KJ_G_TO_ERG_G - ideal_energy
                    ),
                ))
            object.__setattr__(self, "_excess_cache", cached)
        return cached

    def _excess(self, log_pressure: FloatArray, log_temperature: FloatArray):
        """Hermite excess (phi, psi) and their log-T derivatives at fixed P."""

        grid = np.log(self.temperature_grid)
        n = grid.size
        isotherms = self._excess_isotherms()
        lower = np.clip(np.searchsorted(grid, log_temperature, side="right") - 1, 0, n - 2)
        phi = np.empty_like(log_pressure)
        psi = np.empty_like(log_pressure)
        dphi = np.empty_like(log_pressure)
        dpsi = np.empty_like(log_pressure)
        inside = (log_temperature >= grid[0]) & (log_temperature <= grid[-1])

        def values(k, x):
            low, high, phi_curve, psi_curve = isotherms[k]
            # Below the lowest tabulated density (1e-10 g cm^-3) the excess is
            # held at its dilute endpoint value: zero to 1e-6 for T <= 6000 K,
            # where it is exact; it omits only the growth of thermal He
            # ionization at still lower density for T >~ 1e4 K. Higher
            # pressures than tabulated remain outside the domain.
            ok = x <= high
            clipped = np.clip(x, low, high)
            return phi_curve(clipped), psi_curve(clipped), ok

        for i in np.unique(lower):
            sel = lower == i
            x = log_pressure[sel]
            y = log_temperature[sel]
            f0, g0, ok0 = values(i, x)
            f1, g1, ok1 = values(i + 1, x)
            h = grid[i + 1] - grid[i]
            secant_f, secant_g = (f1 - f0) / h, (g1 - g0) / h
            # Monotone (Fritsch-Carlson/PCHIP) node slopes where the
            # neighbouring isotherm covers this pressure, else the secant.
            # This keeps the tabulated monotonicity of the excess energy
            # (no negative c_P from cubic overshoot near ionization).
            d0f, d0g = secant_f.copy(), secant_g.copy()
            if i > 0:
                fm, gm, okm = values(i - 1, x)
                hm = grid[i] - grid[i - 1]
                d0f = np.where(okm, _pchip_slope((f0 - fm) / hm, secant_f, hm, h), d0f)
                d0g = np.where(okm, _pchip_slope((g0 - gm) / hm, secant_g, hm, h), d0g)
            d1f, d1g = secant_f.copy(), secant_g.copy()
            if i + 2 < n:
                fp, gp, okp = values(i + 2, x)
                hp = grid[i + 2] - grid[i + 1]
                d1f = np.where(okp, _pchip_slope(secant_f, (fp - f1) / hp, h, hp), d1f)
                d1g = np.where(okp, _pchip_slope(secant_g, (gp - g1) / hp, h, hp), d1g)
            t = (y - grid[i]) / h
            h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
            h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
            e00, e10 = (6 * t**2 - 6 * t) / h, 3 * t**2 - 4 * t + 1
            e01, e11 = (-6 * t**2 + 6 * t) / h, 3 * t**2 - 2 * t
            phi[sel] = h00 * f0 + h10 * h * d0f + h01 * f1 + h11 * h * d1f
            psi[sel] = h00 * g0 + h10 * h * d0g + h01 * g1 + h11 * h * d1g
            dphi[sel] = e00 * f0 + e10 * d0f + e01 * f1 + e11 * d1f
            dpsi[sel] = e00 * g0 + e10 * d0g + e01 * g1 + e11 * d1g
            inside[sel] &= np.where(t <= 1e-14, ok0, np.where(t >= 1 - 1e-14, ok1, ok0 & ok1))
        return phi, psi, dphi, dpsi, inside

    def thermodynamics(
        self, gas_pressure: ArrayLike, temperature: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, NDArray[np.bool_]]:
        """Analytic ``(rho, c_P, Q, nabla_ad, inside)`` of the ideal-excess EOS.

        ``Q = -dln(rho)/dln(T)`` at fixed P. Only available for
        ``interpolation='ideal-excess'``.
        """

        if self.interpolation != "ideal-excess":
            raise ValueError("analytic REOS thermodynamics require interpolation='ideal-excess'")
        pressure, temp = np.broadcast_arrays(
            np.asarray(gas_pressure, dtype=np.float64),
            np.asarray(temperature, dtype=np.float64),
        )
        shape = pressure.shape
        p, t = pressure.ravel(), temp.ravel()
        phi, _, dphi, dpsi, inside = self._excess(np.log(p), np.log(t))
        density = p * HELIUM_MASS / (BOLTZMANN * t) * np.exp(phi)
        expansion = 1.0 - dphi
        specific_heat = (
            1.5 * BOLTZMANN / HELIUM_MASS + dpsi / t + p * expansion / (density * t)
        )
        gradient = p * expansion / (density * t * specific_heat)
        return tuple(a.reshape(shape) for a in (density, specific_heat, expansion, gradient, inside))


def _hm_excess_weight(mean_ion_charge: FloatArray) -> FloatArray:
    """Smooth C2 ramp of the trusted excess: 1 where helium is neutral, 0 where it ionizes.

    The weight is a smoothstep in ln(mean charge), falling from 1 below
    0.005 to 0 above 0.08 (mean charge per atom in HM).
    """

    x = np.clip(
        (np.log(0.08) - np.log(np.maximum(mean_ion_charge, 1.0e-300)))
        / (np.log(0.08) - np.log(0.005)),
        0.0,
        1.0,
    )
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


_HM_EXCESS_LOG_PRESSURE = (np.log(1.0e4), np.log(1.0e13))
_HM_EXCESS_FULL_LOG_PRESSURE = np.log(1.0e5)
_HM_EXCESS_PRESSURE_STEP = 0.05 * np.log(10.0)
# Neutral-fluid nodes, and the hotter nodes that carry the excess to the
# ionizing gas through the HM neutral fraction.
_HM_EXCESS_TEMPERATURE_RANGE = (1.0e3, 2.0e4, 3.0e5)
_HM_EXCESS_HOT_NODES = (3.0e4, 4.0e4, 6.0e4, 1.0e5, 2.0e5)
_HM_EXCESS_POWER = 1.3


@dataclass(frozen=True)
class _HMExcessSplines:
    """Excess Gibbs potential ``Phi = G_ex/(R T)`` on the table isotherms.

    For each isotherm: splines in ln P of ``Phi``, its ln-T slope
    ``S = -h_ex/(R T)`` and the second ln-T derivative ``M`` of a quintic
    Hermite (C3) interpolant across the isotherms, all for the excess of
    REOS3 over the HM EOS, weighted by :func:`_hm_excess_weight`.
    """

    log_temperature: FloatArray
    phi: tuple
    slope: tuple
    curvature: tuple

    def evaluate(self, log_pressure: FloatArray, log_temperature: FloatArray):
        """``(phi, phi_p, phi_t, phi_tt, phi_pt)`` with ``p = ln P``, ``t = ln T``.

        Zero below the lowest and at the highest pressure of the fit, and
        constant potential outside the temperature range (clamped ln T).
        """

        grid = self.log_temperature
        lp = np.asarray(log_pressure, dtype=np.float64).ravel()
        lt = np.clip(np.asarray(log_temperature, dtype=np.float64).ravel(), grid[0], grid[-1])
        inside = (lp >= self.phi[0].x[0]) & (lp <= self.phi[0].x[-1])
        lq = np.clip(lp, self.phi[0].x[0], self.phi[0].x[-1])
        k = np.clip(np.searchsorted(grid, lt, side="right") - 1, 0, grid.size - 2)
        out = [np.zeros_like(lp) for _ in range(5)]
        for i in np.unique(k):
            sel = k == i
            x = lq[sel]
            h = grid[i + 1] - grid[i]
            t = (lt[sel] - grid[i]) / h
            f0, f1 = self.phi[i](x), self.phi[i + 1](x)
            p0, p1 = self.phi[i](x, 1), self.phi[i + 1](x, 1)
            s0, s1 = self.slope[i](x), self.slope[i + 1](x)
            q0, q1 = self.slope[i](x, 1), self.slope[i + 1](x, 1)
            m0, m1 = self.curvature[i](x), self.curvature[i + 1](x)
            r0, r1 = self.curvature[i](x, 1), self.curvature[i + 1](x, 1)
            value = _quintic_hermite(t, h, f0, f1, s0, s1, m0, m1)
            dvalue = _quintic_hermite(t, h, p0, p1, q0, q1, r0, r1)
            out[0][sel], out[2][sel], out[3][sel] = value
            # d/dlnP of the same polynomial (its coefficients are ln-P data).
            out[1][sel], out[4][sel] = dvalue[0], dvalue[1]
        for j in range(5):
            out[j] = np.where(inside, out[j], 0.0)
        shape = np.asarray(log_pressure, dtype=np.float64).shape
        return tuple(o.reshape(shape) for o in out)


def _quintic_hermite(t, h, f0, f1, s0, s1, m0, m1):
    """Quintic Hermite value, first and second derivatives in ``x = x0 + t h``."""

    a0, a1, a2 = f0, h * s0, 0.5 * h * h * m0
    d = f1 - f0 - a1 - a2
    e = h * s1 - a1 - 2.0 * a2
    g = 0.5 * h * h * m1 - a2
    a3 = 10.0 * d - 4.0 * e + g
    a4 = -15.0 * d + 7.0 * e - 2.0 * g
    a5 = 6.0 * d - 3.0 * e + g
    value = a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    first = (a1 + t * (2.0 * a2 + t * (3.0 * a3 + t * (4.0 * a4 + t * 5.0 * a5)))) / h
    second = (
        2.0 * a2 + t * (6.0 * a3 + t * (12.0 * a4 + t * 20.0 * a5))
    ) / (h * h)
    return value, first, second


def _quintic_node_curvature(grid, value, slope):
    """Node second derivatives that make a quintic Hermite interpolant C3.

    ``value`` and ``slope`` are ``(isotherm, row)`` arrays.  Natural ends.
    """

    n = grid.size
    h = np.diff(grid)
    a = np.zeros((n, n))
    rhs = np.zeros((n, value.shape[1]))
    a[0, 0] = a[-1, -1] = 1.0
    for j in range(1, n - 1):
        hl, hr = h[j - 1], h[j]
        # Third derivative of the left interval at its right end equals that
        # of the right interval at its left end.
        a[j, j - 1] = -3.0 / hl
        a[j, j] = 9.0 / hl + 9.0 / hr
        a[j, j + 1] = -3.0 / hr
        rhs[j] = (
            -(60.0 * (value[j] - value[j - 1]) / hl**3
              - 24.0 * slope[j - 1] / hl**2 - 36.0 * slope[j] / hl**2)
            + (60.0 * (value[j + 1] - value[j]) / hr**3
               - 36.0 * slope[j] / hr**2 - 24.0 * slope[j + 1] / hr**2)
        )
    return np.linalg.solve(a, rhs)


def read_helium_reos3_table(path: str | Path) -> HeliumREOS3Table:
    """Read Becker et al. (2014) VizieR table 3.

    The four whitespace-separated columns are density [g cm^-3], temperature
    [K], pressure [GPa], and specific internal energy [kJ g^-1].
    """

    source_path = Path(path)
    values = np.loadtxt(source_path, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"{source_path} is not a four-column He-REOS.3 table")
    density, temperature, pressure_gpa, energy = values.T
    temperature_grid = np.unique(temperature)
    density_rows: list[FloatArray] = []
    pressure_rows: list[FloatArray] = []
    energy_rows: list[FloatArray] = []
    for local_temperature in temperature_grid:
        selected = temperature == local_temperature
        density_rows.append(np.asarray(density[selected]))
        pressure_rows.append(np.asarray(pressure_gpa[selected] * GPA_TO_DYNE_CM2))
        energy_rows.append(np.asarray(energy[selected]))
    return HeliumREOS3Table(
        np.asarray(temperature_grid),
        tuple(density_rows),
        tuple(pressure_rows),
        tuple(energy_rows),
    )
