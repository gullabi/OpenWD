"""Magnetic hydrogen (DAH) line opacity, surface geometry and polarized transfer.

Balmer opacity is represented by three Zeeman polarization manifolds
(``Delta m = -1, 0, +1``).  Each manifold array is the opacity the line would
have if all its oscillator strength were in that polarization, so an
unpolarized isotropic radiation field sees their arithmetic mean and a ray at
angle ``psi`` to the field sees

``eta_I = kappa_pi sin^2(psi)/2 + (kappa_- + kappa_+)(1 + cos^2 psi)/4``,
``eta_Q = [kappa_pi/2 - (kappa_- + kappa_+)/4] sin^2 psi``,
``eta_V = (kappa_+ - kappa_-) cos(psi) / 2``,

with the magneto-optical ``rho_Q, rho_V`` built identically from the
Kramers--Kronig (Hilbert) partners of the manifolds.  ``Delta m = +1`` is the
blue (``q = +1``) component throughout, for lines and the RWA continuum,
and every dispersion profile is positive on the low-frequency side, as in
Landi Degl'Innocenti & Landolfi (2004).

Two atomic regimes share this representation.

* ``B <= 1 MG`` everywhere on the visible disk: Halpha--H22 are translated
  in frequency by the normal-triplet displacement ``e B / (4 pi m_e c)``.
* Stronger fields: Halpha--H12 component wavelengths and Boltzmann-weighted
  strengths come from the public Schimeczek--Wunner H2db calculation. H13+
  are omitted because the database has no matching transitions.

Every component carries a frequency-normalized Kurucz/Griem profile, and
the complete component opacity (including stimulated emission) is
normalized to the parent-line strength before ray-angle weighting. The
zero-field profiles are translated rather than solving a simultaneous
Stark--Zeeman problem.

The emergent flux is a projected-area sum of specific intensities over
surface cells, each with its own field modulus, field--ray angle and limb
cosine.  Coherent scattering is solved exactly for the angle-averaged opacity
of each cell's atmosphere and enters every ray as an unpolarized source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .atmosphere import Atmosphere
from .constants import (
    BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE_ESU, HYDROGEN_MASS, LIGHT_SPEED, PI, PLANCK,
)
from .magnetic_atomic import H2dbEnergyDatabase, H2dbTransition, H2dbTransitionDatabase, MotionalStarkTable
from .magnetic_continuum import (
    explicit_rwa_hydrogen_bound_free_mass_absorption_coefficient,
    hydrogen_free_free_mass_absorption_coefficient,
    isotropic_free_electron_opacity,
    magnetized_free_electron_manifolds,
)
from .molecules import H2H2CollisionInducedAbsorptionTable
from .opacity import BALMER_LINES
from .spectrum import Spectrum, StokesSpectrum

try:
    from . import _rt
except ImportError:  # pragma: no cover - optional C extension
    _rt = None


FloatArray = NDArray[np.float64]

# Normal Zeeman frequency displacement, e B / (4 pi m_e c), in Hz/G.
LINEAR_ZEEMAN_FREQUENCY_HZ_PER_GAUSS = (
    ELEMENTARY_CHARGE_ESU / (4.0 * PI * ELECTRON_MASS * LIGHT_SPEED)
)
# Above this local field the quadratic Zeeman effect is no longer small for
# the upper Balmer levels, and the H2db atom is used.
WEAK_FIELD_MAXIMUM_MEGAGAUSS = 1.0
MAXIMUM_H2DB_BALMER_UPPER_LEVEL = 12
DAH_WAVELENGTH_RANGE_ANGSTROM = (1_000.0, 10_500.0)
# Magneto-optical profiles are nonlocal in frequency; line manifolds are built
# on this range and continuum manifolds on the wider one before transforming.
_CONTINUUM_DISPERSION_RANGE_ANGSTROM = (100.0, 500_000.0)
RWA_MAXIMUM_LEVEL = 8
# The isotropic cyclotron profile is a superposition of Gaussians whose widths
# scale with |cos(field, ray)|; enough nodes make that average smooth.
CYCLOTRON_ANGULAR_NODES = 12

PolarizedTransfer = Literal["full-stokes-iquv", "scalar-stokes-i"]


@dataclass(frozen=True)
class LinearZeemanTriplet:
    """Vacuum component wavelengths for a normal Zeeman triplet."""

    sigma_red_angstrom: float
    pi_angstrom: float
    sigma_blue_angstrom: float


def linear_zeeman_triplet(
    rest_wavelength_angstrom: float,
    field_strength_megagauss: float,
) -> LinearZeemanTriplet:
    """Return frequency-shifted normal-triplet wavelengths (``B <= 1 MG``)."""

    field = _validate_field(field_strength_megagauss)
    if field > WEAK_FIELD_MAXIMUM_MEGAGAUSS:
        raise ValueError(
            f"the normal triplet is limited to B <= {WEAK_FIELD_MAXIMUM_MEGAGAUSS:g} MG"
        )
    wavelength = float(rest_wavelength_angstrom)
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("rest_wavelength_angstrom must be finite and positive")
    center = LIGHT_SPEED / (wavelength * 1.0e-8)
    shift = LINEAR_ZEEMAN_FREQUENCY_HZ_PER_GAUSS * field * 1.0e6
    return LinearZeemanTriplet(
        LIGHT_SPEED / (center - shift) / 1.0e-8,
        wavelength,
        LIGHT_SPEED / (center + shift) / 1.0e-8,
    )


def _validate_field(field_strength_megagauss: float) -> float:
    field = float(field_strength_megagauss)
    if not np.isfinite(field) or field < 0.0:
        raise ValueError("field_strength_megagauss must be finite and nonnegative")
    return field


def _validate_grid(wavelength_angstrom: ArrayLike) -> FloatArray:
    wavelength = np.ascontiguousarray(wavelength_angstrom, dtype=np.float64)
    if (
        wavelength.ndim != 1
        or wavelength.size < 2
        or np.any(~np.isfinite(wavelength))
        or np.any(wavelength <= 0.0)
        or np.any(np.diff(wavelength) <= 0.0)
    ):
        raise ValueError(
            "wavelength_angstrom must be a finite, positive, increasing 1D array"
        )
    return wavelength


# ---------------------------------------------------------------------------
# Polarization manifolds


@dataclass(frozen=True)
class PolarizedOpacity:
    """Opacity of the ``Delta m = -1, 0, +1`` manifolds in cm^2 g^-1.

    Arrays have shape ``(wavelength, depth)``.  Their mean is the opacity seen
    by unpolarized isotropic radiation.
    """

    minus: FloatArray
    pi: FloatArray
    plus: FloatArray

    @classmethod
    def zeros(cls, shape: tuple[int, int]) -> "PolarizedOpacity":
        return cls(np.zeros(shape), np.zeros(shape), np.zeros(shape))

    @classmethod
    def unpolarized(cls, opacity: FloatArray) -> "PolarizedOpacity":
        return cls(opacity, opacity, opacity)

    def isotropic(self) -> FloatArray:
        return (self.minus + self.pi + self.plus) / 3.0

    def __add__(self, other: "PolarizedOpacity") -> "PolarizedOpacity":
        return PolarizedOpacity(
            self.minus + other.minus, self.pi + other.pi, self.plus + other.plus
        )

    def scaled(self, factor: FloatArray) -> "PolarizedOpacity":
        return PolarizedOpacity(
            self.minus * factor, self.pi * factor, self.plus * factor
        )

    def subset(self, indices: NDArray[np.int64]) -> "PolarizedOpacity":
        return PolarizedOpacity(
            self.minus[indices], self.pi[indices], self.plus[indices]
        )

    def stokes(self, cosine: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(eta_I, eta_Q, eta_V)`` for a ray--field angle cosine."""

        cosine_squared = float(cosine) ** 2
        sine_squared = 1.0 - cosine_squared
        sigma = self.minus + self.plus
        eta_i = 0.5 * self.pi * sine_squared + 0.25 * sigma * (1.0 + cosine_squared)
        eta_q = (0.5 * self.pi - 0.25 * sigma) * sine_squared
        eta_v = 0.5 * (self.plus - self.minus) * float(cosine)
        return eta_i, eta_q, eta_v

    def hilbert(self, wavelength_angstrom: FloatArray) -> "PolarizedOpacity":
        """Return the magneto-optical partners of the three manifolds."""

        return PolarizedOpacity(
            frequency_hilbert_dispersion(wavelength_angstrom, self.minus),
            frequency_hilbert_dispersion(wavelength_angstrom, self.pi),
            frequency_hilbert_dispersion(wavelength_angstrom, self.plus),
        )


def frequency_hilbert_dispersion(
    wavelength_angstrom: FloatArray,
    absorption_profile: FloatArray,
    *,
    chunk: int = 512,
) -> FloatArray:
    """Return the Kramers--Kronig partner of a sampled absorption profile.

    The profile is taken as piecewise linear in frequency between the given
    (non-uniform) nodes and zero outside them, for which the principal-value
    Hilbert integral has the closed form
    ``H(x) = [sum_j c_j(x) ln|x - y_j| - (f_last - f_first)] / pi``, with
    ``c_j`` the jump of the local linear interpolant at node ``j``.  This
    resolves every structure the nodes resolve (an FFT on a uniform
    frequency mesh spanning the optical cannot).  The result
    ``psi = -H`` is positive on the low-frequency side of an isolated line,
    the Faraday--Voigt convention of
    :func:`emergent_stokes_specific_intensity`.

    When at least ``_UNIFORM_BLOCK_MINIMUM`` consecutive nodes are equally
    spaced in wavelength (an observation grid), the same sum is evaluated
    with that block's self-interaction as an FFT convolution
    (:func:`_hilbert_with_uniform_block`); the result is unchanged to
    rounding.
    """

    profile = np.asarray(absorption_profile, dtype=np.float64)
    if profile.ndim != 2 or profile.shape[0] != wavelength_angstrom.size:
        raise ValueError("absorption_profile must have shape (wavelength, depth)")
    if not np.all(np.isfinite(profile)):
        raise ValueError("absorption_profile must be finite")
    if not np.any(profile):
        return np.zeros_like(profile)
    # Ascending frequency in units of 1e15 Hz keeps the logarithms well scaled.
    frequency_all = (LIGHT_SPEED / (wavelength_angstrom * 1.0e-8))[::-1] / 1.0e15
    values_all = profile[::-1]
    # Distinct wavelength nodes can round to the same (or a few-ulp-apart)
    # frequency. Only an exact duplicate is a zero-length segment; its slope is
    # 0/0 and would spread NaN to every output. Nodes within 64 relative machine
    # epsilons of the retained (first) node of their group are merged into it,
    # provided each value agrees with the retained value to 1e-9 of the
    # per-depth maximum.
    # Anchoring both tests to the retained node (not to the neighbouring node)
    # bounds the whole group's frequency span and value drift, so a chain of
    # small steps cannot accumulate a large merged error. A larger difference
    # is a jump this continuous interpolant cannot represent and is rejected.
    tolerance = 64.0 * np.finfo(np.float64).eps
    keep = np.ones(frequency_all.size, dtype=bool)
    close = np.flatnonzero(np.diff(frequency_all) <= tolerance * frequency_all[1:]) + 1
    if close.size:
        scale = np.max(np.abs(values_all), axis=0)
        anchor = -1
        for j in close:
            if keep[j - 1]:
                anchor = j - 1
            if frequency_all[j] - frequency_all[anchor] <= tolerance * frequency_all[j]:
                if np.any(np.abs(values_all[j] - values_all[anchor]) > 1.0e-9 * scale):
                    raise ValueError("absorption profile is discontinuous at coincident frequency nodes")
                keep[j] = False
            else:
                anchor = j
    if keep.all():
        block = _uniform_wavelength_block(np.asarray(wavelength_angstrom, dtype=np.float64)[::-1])
        if block is not None:
            return np.asarray(-_hilbert_with_uniform_block(frequency_all, values_all, block, chunk)[::-1])
    frequency = frequency_all[keep]
    values = values_all[keep]
    step = np.diff(frequency)
    slope = np.diff(values, axis=0) / step[:, np.newaxis]
    left_slope = np.vstack((np.zeros((1, values.shape[1])), slope))  # segment j-1
    right_slope = np.vstack((slope, np.zeros((1, values.shape[1]))))  # segment j
    left_value = np.vstack((np.zeros((1, values.shape[1])), values[:-1] + slope * step[:, None]))
    right_value = values.copy()
    right_value[-1] = 0.0
    # c_j(x) = [f_j + s_j (x - y_j)] - [f_{j-1}(y_j) + s_{j-1} (x - y_j)]
    alpha = right_value - left_value - (right_slope - left_slope) * frequency[:, None]
    beta = right_slope - left_slope
    constant = (values[-1] - values[0])[np.newaxis, :]
    # Evaluate at every original node (merged duplicates receive the value at
    # their shared frequency).
    result = np.empty_like(values_all)
    for start in range(0, frequency_all.size, chunk):
        x = frequency_all[start : start + chunk]
        distance = np.abs(x[:, None] - frequency[None, :])
        logarithm = np.log(np.where(distance > 0.0, distance, 1.0))
        result[start : start + chunk] = (
            logarithm @ alpha + x[:, None] * (logarithm @ beta) - constant
        ) / PI
    return np.asarray(-result[::-1])



_UNIFORM_BLOCK_MINIMUM = 1024


def _uniform_wavelength_block(wavelength: FloatArray) -> tuple[int, int] | None:
    """Longest run ``[start, stop)`` of nodes equally spaced in wavelength.

    Equal spacing means within 1e-10 of the step of the run's own linear
    grid. Returns ``None`` below ``_UNIFORM_BLOCK_MINIMUM`` nodes.
    """

    step = np.diff(wavelength)
    breaks = np.flatnonzero(np.abs(np.diff(step)) > 1.0e-9 * np.abs(step[1:])) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [step.size])) + 1
    longest = int(np.argmax(stops - starts))
    start, stop = int(starts[longest]), int(stops[longest])
    if stop - start < _UNIFORM_BLOCK_MINIMUM:
        return None
    run = wavelength[start:stop]
    spacing = (run[-1] - run[0]) / (run.size - 1)
    if np.max(np.abs(run - run[0] - spacing * np.arange(run.size))) > 1.0e-10 * abs(spacing):
        return None
    return start, stop


def _hilbert_with_uniform_block(
    frequency: FloatArray, values: FloatArray, block: tuple[int, int], chunk: int
) -> FloatArray:
    """``pi H`` of :func:`frequency_hilbert_dispersion` at every node.

    Same closed form, written per slope jump ``beta_j`` of the interpolant,
    ``pi H(x) = sum_j beta_j (x - y_j) ln|x - y_j| + f_0 ln|x - y_0|
    - f_N ln|x - y_N| - (f_N - f_0)`` (ascending frequency ``y``). On the
    block, wavelengths ``lambda_k = lambda_a + k d`` give
    ``x_i - y_j = (c d)(i - j) / (lambda_i lambda_j)`` (frequencies here are
    ``c / lambda``), so its self-interaction is a convolution in ``i - j``
    plus separable terms. All other pairs are summed directly.
    """

    n, depth = values.shape
    slope = np.diff(values, axis=0) / np.diff(frequency)[:, np.newaxis]
    zero = np.zeros((1, depth))
    beta = np.vstack((slope, zero)) - np.vstack((zero, slope))
    start, stop = block
    size = stop - start
    total = np.zeros((n, depth))
    # Block self-interaction. In ascending frequency the block's wavelengths
    # decrease by a constant d = lambda_start - lambda_(start+1).
    wave = 1.0 / frequency[start:stop]  # in units of 1 / (1e15 Hz); c drops out below
    spacing = (wave[0] - wave[-1]) / (size - 1)
    log_wave = np.log(wave)
    weight = beta[start:stop] / wave[:, np.newaxis]
    index = np.arange(size, dtype=np.float64)
    first = index[:, np.newaxis] * weight.sum(axis=0) - index @ weight
    weighted = weight * log_wave[:, np.newaxis]
    second = index[:, np.newaxis] * weighted.sum(axis=0) - index @ weighted
    offset = np.arange(-(size - 1), size, dtype=np.float64)
    kernel = offset * np.log(np.where(offset == 0.0, 1.0, np.abs(offset)))
    length = 1 << int(np.ceil(np.log2(3 * size - 2)))
    convolution = np.fft.irfft(
        np.fft.rfft(kernel, length)[:, np.newaxis] * np.fft.rfft(weight, length, axis=0),
        length,
        axis=0,
    )[size - 1 : 2 * size - 1]
    total[start:stop] = (spacing / wave)[:, np.newaxis] * (
        (np.log(spacing) - log_wave)[:, np.newaxis] * first - second + convolution
    )

    def pairs(rows: FloatArray, columns: slice) -> FloatArray:
        difference = rows[:, np.newaxis] - frequency[np.newaxis, columns]
        distance = np.abs(difference)
        return (difference * np.log(np.where(distance > 0.0, distance, 1.0))) @ beta[columns]

    outside = np.concatenate((np.arange(start), np.arange(stop, n)))
    for first_row in range(0, outside.size, chunk):
        rows = outside[first_row : first_row + chunk]
        total[rows] += pairs(frequency[rows], slice(start, stop))
    for columns in (slice(0, start), slice(stop, n)):
        if columns.stop > columns.start:
            for first_row in range(0, n, chunk):
                total[first_row : first_row + chunk] += pairs(
                    frequency[first_row : first_row + chunk], columns
                )
    for node, sign in ((0, 1.0), (n - 1, -1.0)):
        distance = np.abs(frequency - frequency[node])
        total += sign * np.log(np.where(distance > 0.0, distance, 1.0))[:, np.newaxis] * values[node]
    return (total - (values[-1] - values[0])[np.newaxis, :]) / PI


# ---------------------------------------------------------------------------
# Balmer line manifolds


@dataclass(frozen=True)
class BalmerLineTemplate:
    """Zero-field opacity of one Balmer line on its own wavelength mesh."""

    wavelength_angstrom: FloatArray
    mass_absorption_coefficient: FloatArray
    dispersion: FloatArray | None = None
    # Frequency-integrated line opacity per depth [cm^2 g^-1 Hz].
    strength: FloatArray | None = None


def _translated_profile(
    template: BalmerLineTemplate,
    wavelength: FloatArray,
    frequency_shift_hz: float,
    values: FloatArray | None = None,
    *,
    dispersion_center_hz: float | None = None,
) -> FloatArray:
    """Sample a shifted profile, optionally continuing its dispersion wings."""

    values = template.mass_absorption_coefficient if values is None else values
    frequency = LIGHT_SPEED / (wavelength * 1.0e-8) - frequency_shift_hz
    result = np.zeros((wavelength.size, template.mass_absorption_coefficient.shape[1]))
    valid = frequency > 0.0
    source = LIGHT_SPEED / frequency[valid] / 1.0e-8
    mesh = template.wavelength_angstrom
    inside = (source >= mesh[0]) & (source <= mesh[-1])
    valid_nodes = np.flatnonzero(valid)
    if np.any(inside):
        position = source[inside]
        index = np.clip(np.searchsorted(mesh, position) - 1, 0, mesh.size - 2)
        weight = ((position - mesh[index]) / (mesh[index + 1] - mesh[index]))[:, np.newaxis]
        result[valid_nodes[inside]] = (1.0 - weight) * values[index] + weight * values[index + 1]
    if dispersion_center_hz is not None:
        # Match the sampled value at each endpoint to the inverse-detuning
        # Faraday wing. It still applies where the translated source frequency
        # is nonpositive, on the low-frequency side of the shifted component.
        blue = valid_nodes[source < mesh[0]]
        red = np.concatenate((valid_nodes[source > mesh[-1]], np.flatnonzero(~valid)))
        for nodes, edge in ((blue, 0), (red, -1)):
            edge_detuning = LIGHT_SPEED / (mesh[edge] * 1.0e-8) - dispersion_center_hz
            detuning = frequency[nodes] - dispersion_center_hz
            result[nodes] = (edge_detuning / detuning)[:, np.newaxis] * values[edge]
    return result


def _add_translated_profile(
    output: FloatArray, scale: FloatArray, template: BalmerLineTemplate, wavelength: FloatArray,
    frequency_shift_hz: float,
) -> None:
    """``output += scale * _translated_profile(...)`` with a ``(1, depth)`` scale, compiled where possible."""

    compiled = getattr(_rt, "add_interpolated_rows", None)
    if compiled is None:
        output += scale * _translated_profile(template, wavelength, frequency_shift_hz)
        return
    frequency = LIGHT_SPEED / (wavelength * 1.0e-8) - frequency_shift_hz
    valid = np.flatnonzero(frequency > 0.0)
    source = LIGHT_SPEED / frequency[valid] / 1.0e-8
    mesh = template.wavelength_angstrom
    inside = (source >= mesh[0]) & (source <= mesh[-1])
    position = source[inside]
    index = np.clip(np.searchsorted(mesh, position) - 1, 0, mesh.size - 2)
    compiled(
        np.ascontiguousarray(template.mass_absorption_coefficient, dtype=np.float64),
        valid[inside].astype(np.int64), index.astype(np.int64),
        (position - mesh[index]) / (mesh[index + 1] - mesh[index]),
        np.ascontiguousarray(np.broadcast_to(scale, (1, output.shape[1]))[0], dtype=np.float64), output,
    )


# Motional Stark kernel. An atom moving with v_perp across B sees the electric
# field F = v_perp B / c (Pavlov & Meszaros 1993, ApJ 416, 752, Eq. 2.12b). A
# nondegenerate level shifts by -alpha_perp F^2 / 2, so a thermal v_perp gives
# each Zeeman component a one-sided exponential profile in photon energy with
# mean s = Delta alpha kT beta^2 / M (atomic units, beta = B / B_au, M = m_p +
# m_e), on the red side for Delta alpha > 0 (Pavlov & Meszaros 1993, Eqs. 2.23,
# 3.27-3.31; Rosato 2023, JQSRT 306, 108628, Eq. 3).
_ATOMIC_UNIT_FIELD_MEGAGAUSS = 2_350.517_57
_HYDROGEN_ATOM_MASS_ELECTRON_MASSES = 1_837.152_673_43


def motional_stark_shift_hz(
    delta_alpha: float, field_strength_megagauss: float, temperature: FloatArray
) -> FloatArray:
    """Mean motional shift s in Hz (positive towards lower frequency)."""

    beta = field_strength_megagauss / _ATOMIC_UNIT_FIELD_MEGAGAUSS
    return (delta_alpha * BOLTZMANN * np.asarray(temperature) * beta**2
            / _HYDROGEN_ATOM_MASS_ELECTRON_MASSES / PLANCK)


def motional_stark_profile(
    detuning_hz: ArrayLike, doppler_sigma_hz: ArrayLike, shift_hz: ArrayLike
) -> FloatArray:
    """Unit-area one-sided exponential of mean ``shift_hz`` convolved with a Gaussian.

    ``detuning_hz`` is the component frequency minus the frequency, so a
    positive shift is a red wing; ``doppler_sigma_hz`` is the Gaussian standard
    deviation. As the shift goes to zero the Gaussian is recovered.
    """

    from scipy.special import erfc, erfcx

    x, sigma, shift = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (
        detuning_hz, doppler_sigma_hz, shift_hz)))
    x = np.where(shift < 0.0, -x, x)
    s = np.maximum(np.abs(shift), 1.0e-12 * sigma)
    z = (sigma / s - x / sigma) / np.sqrt(2.0)
    result = np.empty(x.shape)
    core = z >= 0.0
    result[core] = np.exp(-0.5 * (x[core] / sigma[core])**2) * erfcx(z[core])
    wing = ~core  # here x > sigma^2/s, so the exponent stays negative
    result[wing] = np.exp(0.5 * (sigma[wing] / s[wing])**2 - x[wing] / s[wing]) * erfc(z[wing])
    return result / (2.0 * s)


def _doppler_smoothed_cdf(
    x: FloatArray, knots: FloatArray, cumulative: FloatArray, sigma: FloatArray
) -> FloatArray:
    """Piecewise-linear cumulative strength through (knots, cumulative) [depth,
    knot] convolved with a Gaussian of standard deviation sigma [depth], at the
    sorted points x. The convolution of a linear spline is the spline plus, at
    each knot with slope change ds, ds h(x - q), h(u) = sigma (phi(z) - |z|
    Phi(-|z|)), z = u/sigma (the convolved ramp u Phi(z) + sigma phi(z) minus
    max(u, 0)); h is negligible beyond 7 sigma, so only nearby x are touched.
    Knots closer than 1e-6 sigma are spread to that distance (a step becomes a
    steep ramp)."""

    from scipy.special import ndtr

    result = np.empty((x.size, sigma.size))
    for d in range(sigma.size):
        eps = 1.0e-6 * sigma[d] * np.arange(knots.shape[1])
        q = np.maximum.accumulate(knots[d] - eps) + eps
        result[:, d] = np.interp(x, q, cumulative[d])
        kink = np.diff(np.concatenate(([0.0], np.diff(cumulative[d]) / np.diff(q), [0.0])))
        lo, hi = np.searchsorted(x, q - 7.0 * sigma[d]), np.searchsorted(x, q + 7.0 * sigma[d])
        j = np.repeat(np.arange(q.size), hi - lo)
        i = np.arange(j.size) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + lo[j]
        z = np.abs(x[i] - q[j]) / sigma[d]
        h = sigma[d] * (np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi) - z * ndtr(-z))
        result[:, d] += np.bincount(i, weights=kink[j] * h, minlength=x.size)
    return result


def _motional_stark_template(
    template: BalmerLineTemplate,
    component_frequency: float,
    shift_hz: FloatArray | None,
    temperature: FloatArray,
    dispersion: bool,
    profile: tuple[FloatArray, FloatArray] | None = None,
) -> BalmerLineTemplate:
    """Sample a component's motional kernel in its physical frequency frame.

    With ``profile`` (``MotionalStarkTable.profile_at``: knots [A from the
    component] and cumulative strength) the exact F-averaged profile, convolved
    with the thermal Doppler Gaussian, replaces the exponential of mean
    ``shift_hz``; its area is the strength in the component's window over the
    F = 0 line, and it is cell-averaged on the mesh, so the area is kept.
    """

    from ._compat import trapezoid

    if template.strength is None:
        raise ValueError("the motional kernel needs a template with its line strength")
    sigma = component_frequency * np.sqrt(BOLTZMANN * temperature / HYDROGEN_MASS) / LIGHT_SPEED
    wide = 8.0 * sigma.max()
    if profile is not None:
        # knots in Hz from the component, positive towards lower frequency (red)
        knots = component_frequency - LIGHT_SPEED / (
            (LIGHT_SPEED / component_frequency / 1.0e-8 + profile[0]) * 1.0e-8)
        blue = max(wide, LIGHT_SPEED / 9.0e-6 - component_frequency)
        red = max(wide, component_frequency - LIGHT_SPEED / 2.5e-4)
        tail = np.geomspace(sigma.min(), wide + np.abs(knots).max(), 300)
        detuning = np.unique(np.concatenate((
            np.arange(-wide, wide, sigma.min() / 4.0), -tail, tail,
            -np.geomspace(wide, blue, 150), np.geomspace(wide, red, 150), knots.ravel())))
        # knots of different depths can nearly coincide; keep nodes at least 1e-6 Doppler widths apart
        detuning = detuning[np.concatenate(([True], np.diff(detuning) > 1.0e-6 * sigma.min()))]
        detuning = detuning[detuning < component_frequency]
        mesh, distinct = np.unique(
            LIGHT_SPEED / (component_frequency - detuning) / 1.0e-8, return_index=True
        )
        detuning = detuning[distinct]
        edges = np.concatenate((detuning[:1], 0.5 * (detuning[1:] + detuning[:-1]), detuning[-1:]))
        opacity = template.strength[np.newaxis, :] * np.diff(
            _doppler_smoothed_cdf(edges, knots, profile[1], sigma), axis=0) / np.diff(edges)[:, np.newaxis]
        return BalmerLineTemplate(
            mesh, opacity, frequency_hilbert_dispersion(mesh, opacity) if dispersion else None)
    tail_extent = wide + 20.0 * np.abs(shift_hz).max()
    if not np.isfinite(tail_extent):
        raise ValueError("motional Stark width must be finite")
    # Cover at least 900--25000 A for dispersion. Extend on the broadened side
    # as needed while keeping every red-tail node at a positive photon frequency.
    blue = max(wide, LIGHT_SPEED / 9.0e-6 - component_frequency)
    red = max(wide, component_frequency - LIGHT_SPEED / 2.5e-4)
    side = -1.0 if shift_hz[0] < 0.0 else 1.0
    if side < 0.0:
        blue = max(blue, tail_extent)
    else:
        tail_extent = min(tail_extent, np.nextafter(component_frequency, 0.0))
        red = max(red, tail_extent)
    tail = np.geomspace(sigma.min(), tail_extent, 300)
    detuning = np.unique(np.concatenate((
        np.arange(-wide, wide, sigma.min() / 4.0), side * tail,
        -np.geomspace(wide, blue, 150), np.geomspace(wide, red, 150))))
    mesh, distinct = np.unique(
        LIGHT_SPEED / (component_frequency - detuning) / 1.0e-8, return_index=True
    )
    detuning = detuning[distinct]
    profile = motional_stark_profile(
        detuning[:, np.newaxis], sigma[np.newaxis, :], shift_hz[np.newaxis, :])
    # Keep the component's oscillator strength when the mathematical red tail
    # would extend past zero photon frequency.
    area = trapezoid(profile, detuning, axis=0)
    opacity = profile * (template.strength / area)[np.newaxis, :]
    return BalmerLineTemplate(
        mesh, opacity, frequency_hilbert_dispersion(mesh, opacity) if dispersion else None)


def _kurucz_griem_templates(
    atmosphere: Atmosphere, maximum_upper_level: int, include_dispersion: bool
) -> dict[int, BalmerLineTemplate]:
    from .kurucz_griem import kurucz_griem_templates

    return kurucz_griem_templates(
        atmosphere, maximum_upper_level=maximum_upper_level,
        include_dispersion=include_dispersion,
    )


def weak_field_balmer_manifolds(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    *,
    templates: dict[int, BalmerLineTemplate] | None = None,
    dispersion: bool = False,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Return normal-triplet manifolds of the complete H3--H22 opacity.

    Every line is translated by the same normal-triplet displacement.  With
    ``dispersion`` the magneto-optical manifolds are returned as well,
    translated from each line's exact Hilbert partner.
    """

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    if field > WEAK_FIELD_MAXIMUM_MEGAGAUSS:
        raise ValueError("the linear-Zeeman branch is limited to B <= 1 MG")
    if templates is None:
        templates = _kurucz_griem_templates(atmosphere, 22, dispersion)
    shift = LINEAR_ZEEMAN_FREQUENCY_HZ_PER_GAUSS * field * 1.0e6
    shape = (wavelength.size, atmosphere.n_depth)
    opacity = {q: np.zeros(shape) for q in (-1, 0, 1)}
    phase = {q: np.zeros(shape) for q in (-1, 0, 1)}
    rest_frequencies = {
        line.upper_level: LIGHT_SPEED / (line.wavelength_vacuum_angstrom * 1.0e-8)
        for line in BALMER_LINES
    }
    for upper_level, template in templates.items():
        rest_frequency = rest_frequencies[upper_level]
        for q in (-1, 0, 1):
            correction = _stimulated_emission_ratio(
                atmosphere.temperature, rest_frequency, rest_frequency + q * shift
            )[np.newaxis, :]
            _add_translated_profile(opacity[q], correction, template, wavelength, q * shift)
            if dispersion:
                phase[q] += correction * _translated_profile(template, wavelength, q * shift, template.dispersion)
    result = PolarizedOpacity(opacity[-1], opacity[0], opacity[1])
    if dispersion:
        return result, PolarizedOpacity(phase[-1], phase[0], phase[1])
    return result


def _stimulated_emission_ratio(
    temperature: FloatArray, rest_frequency: float, component_frequency: float
) -> FloatArray:
    """Replace the rest-frequency factor already included in a DA template."""

    inverse_thermal_frequency = PLANCK / (BOLTZMANN * temperature)
    return np.expm1(-component_frequency * inverse_thermal_frequency) / np.expm1(
        -rest_frequency * inverse_thermal_frequency
    )


def _motional_stark_field_bracket(
    table: MotionalStarkTable, field: float,
) -> tuple[float, float, float] | None:
    """Bracket the field by model samples for a continuous kernel transition."""

    if not table.profiles:
        return None  # Legacy second-order-only tables keep their original selection.
    grid = np.union1d(table.field_megagauss, table.profile_field_megagauss)
    if grid.size < 2:
        return None
    # Join the boundary samples to the existing Stark fallback over one grid
    # interval without extrapolating the tabulated coefficients or profiles.
    grid = np.r_[grid[0] - (grid[1] - grid[0]), grid, grid[-1] + (grid[-1] - grid[-2])]
    upper = int(np.searchsorted(grid, field))
    if upper == 0 or upper == grid.size or grid[upper] == field:
        return None
    left, right = grid[upper - 1], grid[upper]
    return float(left), float(right), float((field - left) / (right - left))


def _motional_stark_kernels(
    table: MotionalStarkTable,
    labels: ArrayLike,
    field: float,
    temperature: FloatArray,
    bracket: tuple[float, float, float] | None,
    motional_scale: float,
) -> tuple[tuple[float, float, tuple[FloatArray, FloatArray] | None], ...]:
    """Return weights, polarizabilities and profiles for the local component."""

    def lookup(sample: float) -> tuple[float, tuple[FloatArray, FloatArray] | None]:
        delta_alpha = table.delta_alpha_at(labels, sample)
        profile = None if np.isfinite(delta_alpha) else table.profile_at(labels, sample, temperature)
        return delta_alpha, profile

    def contributions(fraction, delta_alpha, profile):
        if profile is None or motional_scale >= 1.0:
            return ((fraction, delta_alpha, profile),)
        doppler = ((fraction * (1.0 - motional_scale), 0.0, None),)
        if motional_scale == 0.0:
            return doppler
        return doppler + ((fraction * motional_scale, delta_alpha, profile),)

    if bracket is None:
        return contributions(1.0, *lookup(field))
    left, right, fraction = bracket
    left_alpha, left_profile = lookup(left)
    right_alpha, right_profile = lookup(right)
    if np.isfinite(left_alpha) and np.isfinite(right_alpha):
        return ((1.0, (1.0 - fraction) * left_alpha + fraction * right_alpha, None),)
    if not (np.isfinite(left_alpha) or np.isfinite(right_alpha)):
        if left_profile is None and right_profile is None:
            return ((1.0, np.nan, None),)
        if left_profile is not None and right_profile is not None:
            profile = table.profile_at(labels, field, temperature)
            if profile is not None:
                return contributions(1.0, np.nan, profile)
    return contributions(1.0 - fraction, left_alpha, left_profile) + contributions(fraction, right_alpha, right_profile)


def h2db_balmer_manifolds(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    database: H2dbTransitionDatabase,
    *,
    templates: dict[int, BalmerLineTemplate] | None = None,
    maximum_upper_level: int = MAXIMUM_H2DB_BALMER_UPPER_LEVEL,
    dispersion: bool = False,
    finite_nuclear_mass: bool = False,
    motional_stark_table: MotionalStarkTable | None = None,
    motional_scale: float = 1.0,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Return H2db Halpha--H12 manifolds at one local field.

    Component ``i`` of line ``n`` contributes ``3 s_i S_n phi_n`` to its
    manifold, where ``s_i`` are the normalized Boltzmann-weighted H2db
    strengths and ``phi_n`` the zero-field line opacity translated in
    frequency with stimulated emission evaluated at the component frequency.
    ``S_n`` normalizes the complete component weights (including stimulated
    emission) to the zero-field line strength at each depth before ray-angle
    factors are applied.

    The motional Stark table supplies second-order or tabulated kernels.
    Between samples that select different kernels, blend their opacity and
    dispersion at the current component frequency. ``motional_scale`` scales
    the shifts. For a tabulated profile below unit scale it also interpolates
    from the unperturbed Doppler kernel to the tabulated strength distribution.
    """

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    if not (np.isfinite(motional_scale) and motional_scale >= 0.0):
        raise ValueError("motional_scale must be finite and non-negative")
    if not 3 <= maximum_upper_level <= MAXIMUM_H2DB_BALMER_UPPER_LEVEL:
        raise ValueError("maximum_upper_level must lie in 3..12")
    if templates is None:
        templates = _kurucz_griem_templates(atmosphere, maximum_upper_level, dispersion)
    shape = (wavelength.size, atmosphere.n_depth)
    manifolds = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    phases = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    bracket = (
        _motional_stark_field_bracket(motional_stark_table, field)
        if motional_stark_table is not None else None
    )
    for line in BALMER_LINES:
        level = line.upper_level
        if level > maximum_upper_level or level not in database.transitions_by_upper_level:
            continue
        components = database.balmer_components(
            level, line.wavelength_vacuum_angstrom, field, atmosphere.temperature,
            finite_nuclear_mass=finite_nuclear_mass,
        )
        rest_frequency = LIGHT_SPEED / (line.wavelength_vacuum_angstrom * 1.0e-8)
        template = templates[level]
        stimulated = _stimulated_emission_ratio(
            atmosphere.temperature[np.newaxis, :], rest_frequency,
            LIGHT_SPEED / (components.wavelength_angstrom[:, np.newaxis] * 1.0e-8),
        )
        strength_scale = 1.0 / np.sum(
            components.normalized_strength * stimulated, axis=0
        )
        for index, (component_wavelength, delta_m) in enumerate(
            zip(components.wavelength_angstrom, components.delta_m)
        ):
            component_frequency = LIGHT_SPEED / (component_wavelength * 1.0e-8)
            shift = component_frequency - rest_frequency
            weight = 3.0 * (
                components.normalized_strength[index] * strength_scale
                * _stimulated_emission_ratio(
                    atmosphere.temperature, rest_frequency, component_frequency
                )
            )[np.newaxis, :]
            selections = ((1.0, np.nan, None),)
            if motional_stark_table is not None and components.labels is not None:
                selections = _motional_stark_kernels(
                    motional_stark_table, components.labels[index], field, atmosphere.temperature, bracket, motional_scale,
                )
            q = int(np.sign(delta_m))
            for fraction, delta_alpha, profile in selections:
                kernel, translation = template, shift
                if profile is not None:
                    kernel = _motional_stark_template(
                        template, component_frequency, None, atmosphere.temperature,
                        dispersion, (motional_scale * profile[0], profile[1]),
                    )
                    translation = 0.0
                elif np.isfinite(delta_alpha):
                    motional_shift = motional_scale * motional_stark_shift_hz(delta_alpha, field, atmosphere.temperature)
                    kernel = _motional_stark_template(
                        template, component_frequency, motional_shift, atmosphere.temperature, dispersion,
                    )
                    translation = 0.0
                component_weight = weight * fraction
                _add_translated_profile(manifolds[q], component_weight, kernel, wavelength, translation)
                if dispersion:
                    phases[q] += component_weight * _translated_profile(
                        kernel, wavelength, translation, kernel.dispersion,
                    )
    result = PolarizedOpacity(manifolds[-1], manifolds[0], manifolds[1])
    if dispersion:
        return result, PolarizedOpacity(phases[-1], phases[0], phases[1])
    return result


def h2db_intrashell_manifolds(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    database: H2dbTransitionDatabase,
    *,
    dispersion: bool = False,
    finite_nuclear_mass: bool = False,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Return the n=2 -> 2 manifolds (2s0 -> 2p+1, 2p-1 -> 2s0, 2p0 -> 2s0).

    These components exist only in a field, so they have no zero-field line
    to redistribute.  Each contributes to its manifold
    ``3 (pi e^2/m_e c) f (n_2 x_i / rho) (1 - exp(-h nu/kT)) phi_nu``: f and
    the lower-substate share x_i from
    :meth:`H2dbTransitionDatabase.intrashell_components`, n_2 the n=2 shell
    population of ``atmosphere`` (pass the local, field-dependent one), and
    the factor 3 because a manifold holds three times the angle-averaged
    opacity.  phi_nu is a thermal Doppler profile: the linear Stark effect of
    the plasma microfield is quenched for these nondegenerate substates
    (shifts ~1e-6 eV against splittings of ~1 eV), and the motional Stark
    effect of atoms crossing the field is not included.  Its dispersion
    partner is the Dawson part of the Faddeeva function.
    """

    from scipy.special import wofz

    from .opacity import _atmosphere_level_distribution

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    temperature = atmosphere.temperature
    shape = (wavelength.size, atmosphere.n_depth)
    manifolds = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    phases = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    components = database.intrashell_components(
        field, temperature, finite_nuclear_mass=finite_nuclear_mass
    )
    n2_per_gram = (
        _atmosphere_level_distribution(atmosphere, 2).population_density[:, 1]
        / atmosphere.mass_density
    )
    frequency = LIGHT_SPEED / (wavelength * 1.0e-8)
    thermal_speed = np.sqrt(2.0 * BOLTZMANN * temperature / HYDROGEN_MASS)
    for index, center_wavelength in enumerate(components.wavelength_angstrom):
        center = LIGHT_SPEED / (center_wavelength * 1.0e-8)
        width = center * thermal_speed / LIGHT_SPEED
        faddeeva = wofz((frequency[:, np.newaxis] - center) / width[np.newaxis, :])
        strength = (
            3.0 * PI * ELEMENTARY_CHARGE_ESU**2 / (ELECTRON_MASS * LIGHT_SPEED)
            * components.oscillator_strength[index]
            * components.lower_state_fraction[index] * n2_per_gram
            * -np.expm1(-PLANCK * center / (BOLTZMANN * temperature))
            / (np.sqrt(PI) * width)
        )[np.newaxis, :]
        q = int(np.sign(components.delta_m[index]))
        manifolds[q] += strength * faddeeva.real
        if dispersion:
            # Positive on the low-frequency side, as frequency_hilbert_dispersion.
            phases[q] -= strength * faddeeva.imag
    result = PolarizedOpacity(manifolds[-1], manifolds[0], manifolds[1])
    if dispersion:
        return result, PolarizedOpacity(phases[-1], phases[0], phases[1])
    return result


def _paschen_brackett_templates(
    atmosphere: Atmosphere, dispersion: bool
) -> dict[tuple[int, int], BalmerLineTemplate]:
    """Zero-field Paschen and Brackett line opacities on their own meshes.

    Each is OpenWD's Tremblay--Bergeron Stark--Doppler line opacity
    (occupation-probability population of the lower shell, survival of the
    upper level, stimulated emission at the rest frequency), on a mesh as
    the Balmer templates use. The outermost quarter of each wing tapers
    to zero at the mesh endpoint before computing dispersion.
    """

    from .opacity import (
        BRACKETT_LINES, PASCHEN_LINES, _higher_hydrogen_series_mass_absorption_coefficient,
    )
    from .stark import default_brackett_stark_table, default_paschen_stark_table

    templates = {}
    for table, lines in ((default_paschen_stark_table(), PASCHEN_LINES),
                         (default_brackett_stark_table(), BRACKETT_LINES)):
        for line in lines:
            center = line.wavelength_vacuum_angstrom
            mesh = np.unique(np.concatenate((
                center + np.arange(-20.0, 20.0001, 0.02),
                center - np.geomspace(20.0, 0.75 * center, 300),
                center + np.geomspace(20.0, 3.0 * center, 400),
            )))
            opacity = _higher_hydrogen_series_mass_absorption_coefficient(
                atmosphere, mesh, stark_table=table, lines=(line,),
                wavelength_limits_angstrom=(mesh[0], mesh[-1]),
                edge_taper_width_angstrom=((center - mesh[0]) / 4.0, (mesh[-1] - center) / 4.0),
            )
            templates[line.lower_level, line.upper_level] = BalmerLineTemplate(
                mesh, opacity, frequency_hilbert_dispersion(mesh, opacity) if dispersion else None)
    return templates


def _paschen_brackett_lookup_field(
    field: float,
    transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]],
    finite_nuclear_mass: bool,
) -> tuple[float, float]:
    """Check the common table coverage and return the component lookup terms."""

    from .magnetic_atomic import H2DB_REFERENCE_FIELD_MEGAGAUSS, _finite_mass_balmer_terms

    table_field, proton_cyclotron = (
        _finite_mass_balmer_terms(field) if finite_nuclear_mass else (field, 0.0)
    )
    limit = min(track.beta[-1] for group in transitions.values() for track in group)
    if table_field / H2DB_REFERENCE_FIELD_MEGAGAUSS > limit:
        maximum_field = limit * H2DB_REFERENCE_FIELD_MEGAGAUSS
        correction = ""
        if finite_nuclear_mass:
            maximum_field /= _finite_mass_balmer_terms(1.0)[0]
            correction = " with finite-nuclear-mass positions"
        raise ValueError(
            f"B={field:g} MG exceeds the H2db Paschen/Brackett field limit "
            f"of {maximum_field:.3f} MG{correction}"
        )
    return table_field, proton_cyclotron


def h2db_paschen_brackett_manifolds(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]],
    energies: H2dbEnergyDatabase,
    *,
    local: Atmosphere | None = None,
    templates: dict[tuple[int, int], BalmerLineTemplate] | None = None,
    dispersion: bool = False,
    finite_nuclear_mass: bool = False,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Return the manifolds of the H2db components with lower level n=3, 4.

    Component j of the zero-field line n -> n' (Paschen, Brackett) adds
    ``x_j E_j d_j / f_nn' * stim(nu_j)/stim(nu_0) * phi_nn'(nu - nu_j + nu_0)``
    to manifold sign(Delta m), as the Balmer route redistributes its lines:
    phi_nn' is the zero-field line opacity of ``atmosphere`` translated in
    frequency (with its dispersion partner); E_j d_j is the component's
    Delta-m-resolved oscillator strength from H2db (three times the
    isotropic f = E d / 3); x_j is the LTE share of the n shell in the lower
    substate, over all n^2 spin-down substates from the H2db energies.  At
    B -> 0 the x_j E_j d_j of each manifold sum to f_nn', so the isotropic
    mean is phi_nn'.  Unlike the Balmer route, each line is not renormalized
    to its zero-field strength, so strength that the field moves between
    zero-field lines of the same lower level is kept.  Upper levels beyond a
    Stark table (Brackett n' > 14) borrow its last line.  The shell
    population follows ``local`` (the field's EOS) as the Balmer lines do.
    Below the table floor the components lie outside 3400--8000 A and are
    omitted. The lookup field must stay within the common table coverage.
    """

    from .magnetic_atomic import _RYDBERG_ENERGY_ERG, H2DB_REFERENCE_FIELD_MEGAGAUSS
    from .opacity import BRACKETT_LINES, PASCHEN_LINES

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    table_field, proton_cyclotron = _paschen_brackett_lookup_field(field, transitions, finite_nuclear_mass)
    if templates is None:
        templates = _paschen_brackett_templates(atmosphere, dispersion)
    local = atmosphere if local is None else local
    temperature = atmosphere.temperature
    shape = (wavelength.size, atmosphere.n_depth)
    manifolds = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    phases = {-1: np.zeros(shape), 0: np.zeros(shape), 1: np.zeros(shape)}
    floor = max(t.beta[0] for group in transitions.values() for t in group)
    if field / H2DB_REFERENCE_FIELD_MEGAGAUSS >= floor:
        lines = {(line.lower_level, line.upper_level): line for line in (*PASCHEN_LINES, *BRACKETT_LINES)}
        inverse_kt = _RYDBERG_ENERGY_ERG / (BOLTZMANN * temperature)
        for lower in (3, 4):
            shell = np.asarray([
                energies.spin_down_energy_rydberg(lower, orbital, magnetic, field)
                for orbital in range(lower) for magnetic in range(-orbital, orbital + 1)
            ])
            partition = np.sum(np.exp(-(shell - shell.min())[:, np.newaxis] * inverse_kt), axis=0)
            population = _population_scale(atmosphere, local, lower) / partition
            for (level, upper), group in transitions.items():
                if level != lower:
                    continue
                line = lines[lower, min(upper, max(u for n, u in lines if n == lower))]
                template = templates[lower, line.upper_level]
                rest_frequency = LIGHT_SPEED / (line.wavelength_vacuum_angstrom * 1.0e-8)
                for transition in group:
                    energy, dipole, initial = transition.values_at_field(field)
                    if energy * dipole <= 0.0:
                        continue
                    line_energy = (transition.values_at_field(table_field)[0]
                                   - proton_cyclotron * transition.delta_m) if finite_nuclear_mass else energy
                    frequency = line_energy * _RYDBERG_ENERGY_ERG / PLANCK
                    weight = (
                        energy * dipole / line.absorption_oscillator_strength
                        * np.exp(-(initial - shell.min()) * inverse_kt) * population
                        * _stimulated_emission_ratio(temperature, rest_frequency, frequency)
                    )[np.newaxis, :]
                    q = int(np.sign(transition.delta_m))
                    shift = frequency - rest_frequency
                    _add_translated_profile(manifolds[q], weight, template, wavelength, shift)
                    if dispersion:
                        phases[q] += weight * _translated_profile(
                            template, wavelength, shift, template.dispersion,
                            dispersion_center_hz=rest_frequency,
                        )
    result = PolarizedOpacity(manifolds[-1], manifolds[0], manifolds[1])
    if dispersion:
        return result, PolarizedOpacity(phases[-1], phases[0], phases[1])
    return result


def _lyman_templates(atmosphere: Atmosphere, dispersion: bool) -> dict[int, BalmerLineTemplate]:
    """Zero-field Lyman line opacities (Tremblay-Bergeron Stark, no neutral or molecular wings) on own meshes."""

    from .opacity import LYMAN_LINES, lyman_mass_absorption_coefficient

    templates = {}
    for line in LYMAN_LINES[:3]:
        center = line.wavelength_vacuum_angstrom
        mesh = np.unique(np.concatenate((
            center + np.arange(-6.0, 6.0001, 0.01),
            center - np.geomspace(6.0, 0.6 * center, 300),
            center + np.geomspace(6.0, 4.0 * center, 400),
        )))
        opacity = lyman_mass_absorption_coefficient(atmosphere, mesh, lines=(line,))
        templates[line.upper_level] = BalmerLineTemplate(
            mesh, opacity, frequency_hilbert_dispersion(mesh, opacity) if dispersion else None)
    return templates


def lyman_manifolds(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]],
    *,
    local: Atmosphere | None = None,
    templates: dict[int, BalmerLineTemplate] | None = None,
    dispersion: bool = False,
    finite_nuclear_mass: bool = False,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Return the manifolds of the Lyman components 1s0 -> n = 2..4.

    As the Paschen/Brackett route: component j of line n adds
    ``E_j d_j / f_1n * stim(nu_j)/stim(nu_0) * phi_1n(nu - nu_j + nu_0)`` to
    manifold sign(Delta m), with E_j d_j the Delta-m-resolved oscillator
    strength (H2db energy, tools/build_lyman_table.py strength) and phi_1n the
    zero-field Stark line opacity of ``atmosphere``. The only populated lower
    state is spin-down 1s0. Zero-field quasi-molecular Lyman satellites and
    the neutral wing are omitted: they are not known in a field. The
    zero-field Stark kernel includes the linear Stark effect of the l-
    degenerate atom, so its wings are probably too broad where the field
    lifts that degeneracy.
    """

    from .magnetic_atomic import _RYDBERG_ENERGY_ERG, H2DB_REFERENCE_FIELD_MEGAGAUSS
    from .opacity import LYMAN_LINES

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    table_field, proton_cyclotron = _paschen_brackett_lookup_field(field, transitions, finite_nuclear_mass)
    if templates is None:
        templates = _lyman_templates(atmosphere, dispersion)
    local = atmosphere if local is None else local
    population = _population_scale(atmosphere, local, 1)
    shape = (wavelength.size, atmosphere.n_depth)
    manifolds = {q: np.zeros(shape) for q in (-1, 0, 1)}
    phases = {q: np.zeros(shape) for q in (-1, 0, 1)}
    floor = max(t.beta[0] for group in transitions.values() for t in group) * H2DB_REFERENCE_FIELD_MEGAGAUSS
    lines = {line.upper_level: line for line in LYMAN_LINES}
    for (_, upper), group in transitions.items():
        line, template = lines[upper], templates[upper]
        rest_frequency = LIGHT_SPEED / (line.wavelength_vacuum_angstrom * 1.0e-8)
        rest_energy = 1.0 - 1.0 / upper**2
        for transition in group:
            # Strengths and energies are smooth in B: below the first tabulated field keep its strength and
            # scale its displacement linearly to B = 0.
            energy, dipole, _ = transition.values_at_field(max(field, floor))
            strength = max(energy * dipole, 0.0)
            if strength <= 0.0:
                continue
            line_energy = (transition.values_at_field(max(table_field, floor))[0]
                           - proton_cyclotron * transition.delta_m)
            if field < floor:
                line_energy = rest_energy + (line_energy - rest_energy) * field / floor
            frequency = rest_frequency * line_energy / rest_energy
            weight = (
                strength / line.absorption_oscillator_strength * population
                * _stimulated_emission_ratio(atmosphere.temperature, rest_frequency, frequency)
            )[np.newaxis, :]
            q = int(np.sign(transition.delta_m))
            shift = frequency - rest_frequency
            _add_translated_profile(manifolds[q], weight, template, wavelength, shift)
            if dispersion:
                phases[q] += weight * _translated_profile(
                    template, wavelength, shift, template.dispersion, dispersion_center_hz=rest_frequency)
    result = PolarizedOpacity(manifolds[-1], manifolds[0], manifolds[1])
    if dispersion:
        return result, PolarizedOpacity(phases[-1], phases[0], phases[1])
    return result


# ---------------------------------------------------------------------------
# Continuum


def magnetic_continuum(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    field_strength_megagauss: float,
    energy_database: H2dbEnergyDatabase | None,
    *,
    include_rwa_photoionization: bool,
    include_molecular_absorption: bool = False,
    h2_h2_cia_table: H2H2CollisionInducedAbsorptionTable | None = None,
    include_centered_motion: bool = True,
) -> tuple[FloatArray, PolarizedOpacity]:
    """Return the unpolarized true-absorption continuum and the RWA manifolds.

    With the RWA, the ordinary H I bound-free opacity of n=1..8 is replaced
    by the polarization-resolved stationary-state RWA calculation evaluated
    with the atmosphere's own shell populations; free-free, H-minus and
    higher-shell terms are kept.  The dissolved-level pseudo-continuum is
    then attached to each shifted RWA edge instead of the zero-field edges.
    Scattering is excluded.
    """

    from .opacity import (
        hydrogen_bound_free_mass_absorption_coefficient,
        hydrogen_continuum_mass_absorption_coefficient,
        hydrogen_dissolved_level_pseudocontinuum_mass_absorption_coefficient,
    )

    wavelength = _validate_grid(wavelength_angstrom)
    field = _validate_field(field_strength_megagauss)
    continuum = hydrogen_continuum_mass_absorption_coefficient(
        atmosphere,
        wavelength,
        include_electron_scattering=False,
        include_rayleigh_scattering=False,
        include_molecular_absorption=include_molecular_absorption,
        h2_h2_cia_table=h2_h2_cia_table,
    )
    shape = (wavelength.size, atmosphere.n_depth)
    if not include_rwa_photoionization or field == 0.0:
        continuum = continuum + (
            hydrogen_dissolved_level_pseudocontinuum_mass_absorption_coefficient(
                atmosphere, wavelength
            )
        )
        return continuum, PolarizedOpacity.zeros(shape)
    if energy_database is None:
        raise ValueError("RWA photoionization requires the H2db energy database")
    ordinary = hydrogen_bound_free_mass_absorption_coefficient(
        atmosphere, wavelength, maximum_level=RWA_MAXIMUM_LEVEL
    )
    rwa = PolarizedOpacity(
        *(
            explicit_rwa_hydrogen_bound_free_mass_absorption_coefficient(
                atmosphere,
                wavelength,
                field,
                polarization,
                energy_database,
                maximum_level=RWA_MAXIMUM_LEVEL,
                include_centered_motion=include_centered_motion,
            )
            for polarization in (-1, 0, 1)
        )
    )
    return np.maximum(0.0, continuum - ordinary), rwa


def rwa_dispersion(
    atmosphere: Atmosphere,
    wavelength_angstrom: FloatArray,
    field_strength_megagauss: float,
    energy_database: H2dbEnergyDatabase,
    *,
    include_centered_motion: bool = True,
) -> PolarizedOpacity:
    """Return the causal dispersion of the RWA manifolds on the output grid."""

    wavelength = _validate_grid(wavelength_angstrom)
    blue, red = _CONTINUUM_DISPERSION_RANGE_ANGSTROM
    extended = np.unique(
        np.concatenate(
            (
                np.geomspace(blue, wavelength[0], 601)[:-1],
                wavelength,
                np.geomspace(wavelength[-1], red, 401)[1:],
            )
        )
    )
    indices = np.searchsorted(extended, wavelength)
    manifolds = PolarizedOpacity(
        *(
            explicit_rwa_hydrogen_bound_free_mass_absorption_coefficient(
                atmosphere,
                extended,
                field_strength_megagauss,
                polarization,
                energy_database,
                maximum_level=RWA_MAXIMUM_LEVEL,
                include_centered_motion=include_centered_motion,
            )
            for polarization in (-1, 0, 1)
        )
    )
    return manifolds.hilbert(extended).subset(indices)


# ---------------------------------------------------------------------------
# Surface geometry


@dataclass(frozen=True)
class SurfaceCells:
    """Visible-disk quadrature: one emergent ray per cell.

    ``projected_weight`` sums to one; the surface flux is
    ``pi * sum(projected_weight * I(ray))``.
    Polarimetric cells require signed ``field_ray_cosine`` and
    ``field_azimuth_rad`` in one observer basis (z toward the observer).
    """

    field_strength_megagauss: FloatArray
    field_ray_cosine: FloatArray
    ray_mu: FloatArray
    projected_weight: FloatArray
    # Bounds on the continuous visible surface, before quadrature/compression.
    # For a caller-supplied set of rays only their sampled range is known.
    field_bounds_megagauss: tuple[float, float] | None = None
    field_bounds_exact: bool = False
    # Present only for signed polarimetric geometry. Counterclockwise from
    # the observer's positive-Q axis, looking at the source; z is toward us.
    field_azimuth_rad: FloatArray | None = None

    @property
    def maximum_field_megagauss(self) -> float:
        return (
            float(np.max(self.field_strength_megagauss))
            if self.field_bounds_megagauss is None
            else self.field_bounds_megagauss[1]
        )


def _dipole_field_bounds(
    offset: FloatArray, center: FloatArray, inclination: float,
) -> tuple[tuple[float, float], bool]:
    """Unit-polar-field bounds over the closed visible hemisphere.

    Axial offsets have an exact one-dimensional solution: with x=cos(theta)
    along the magnetic axis, 4 B^2=(3 x^2-8 a x+1+4 a^2)/(1+a^2-2 a x)^4.
    Its stationary points satisfy 2 a x^2+(1-7 a^2)x+4 a^3=0.
    Transverse offsets use rigorous distance/angular-factor bounds instead
    of presenting a sampled maximum as a physical limit.
    """

    if offset[0] == 0.0 and offset[1] == 0.0:
        a = float(offset[2])
        sine, cosine = np.sin(inclination), np.cos(inclination)
        lower = -sine if cosine >= 0.0 else -1.0
        upper = 1.0 if cosine >= 0.0 else sine
        roots = np.roots([2.0 * a, 1.0 - 7.0 * a * a, 4.0 * a**3]) if a else [0.0]
        candidates = [lower, upper] + [
            float(np.real(x)) for x in roots
            if abs(np.imag(x)) < 1e-12 and lower <= np.real(x) <= upper
        ]
        x = np.asarray(candidates)
        distance_squared = 1.0 + a * a - 2.0 * a * x
        field = 0.5 * np.sqrt(distance_squared + 3.0 * (x - a)**2) / distance_squared**2
        return (float(field.min()), float(field.max())), True
    radius = float(np.linalg.norm(center))
    transverse = float(np.linalg.norm(center[:2]))
    maximum_dot = radius if center[2] >= 0.0 else transverse
    minimum_dot = -radius if center[2] <= 0.0 else -transverse
    minimum_distance = np.sqrt(1.0 + radius**2 - 2.0 * maximum_dot)
    maximum_distance = np.sqrt(1.0 + radius**2 - 2.0 * minimum_dot)
    return (0.5 / maximum_distance**3, 1.0 / minimum_distance**3), False


def uniform_field_surface_cells(
    field_strength_megagauss: float,
    *,
    field_angle_deg: float | None = None,
    n_mu: int = 4,
    n_direction: int = 3,
    signed_geometry: bool = False,
    sky_position_angle_deg: float = 0.0,
) -> SurfaceCells:
    """Constant field modulus over the disk.

    Without ``field_angle_deg`` the field direction is unknown and taken as
    isotropic relative to each ray; Stokes I depends only on ``|cos psi|``,
    which is then uniform on [0, 1] and integrated with Gauss--Legendre
    nodes.  A specified angle applies to every ray.
    ``signed_geometry=True`` retains polarity and the sky-plane azimuth;
    unknown directions then average both polarities and orthogonal axes.
    """

    field = _validate_field(field_strength_megagauss)
    sky_angle = _sky_position_angle(sky_position_angle_deg, signed_geometry)
    nodes, weights = np.polynomial.legendre.leggauss(int(n_mu))
    mu = 0.5 * (nodes + 1.0)
    mu_weight = 0.5 * weights * mu
    mu_weight /= np.sum(mu_weight)
    if field_angle_deg is None:
        direction, direction_weight = np.polynomial.legendre.leggauss(int(n_direction))
        cosine = 0.5 * (direction + 1.0)
        direction_weight = 0.5 * direction_weight
    else:
        angle = float(field_angle_deg)
        if not np.isfinite(angle) or not 0.0 <= angle <= 180.0:
            raise ValueError("field_angle_deg must lie between 0 and 180 degrees")
        value = np.cos(np.deg2rad(angle))
        cosine = np.asarray([value if signed_geometry else abs(value)])
        direction_weight = np.asarray([1.0])
    azimuth = None
    if signed_geometry:
        if field_angle_deg is None:
            # Mirror the established |cos| quadrature and average two
            # orthogonal transverse axes. This cancels isotropic Q/U/V.
            cosine = np.tile(np.concatenate((cosine, -cosine)), 2)
            direction_weight = np.tile(direction_weight, 4) / 4.0
            azimuth = sky_angle + np.repeat([0.0, PI / 2.0], cosine.size // 2)
        else:
            azimuth = np.full(cosine.size, sky_angle)
    mu_grid, cosine_grid = np.meshgrid(mu, cosine, indexing="ij")
    weight = mu_weight[:, np.newaxis] * direction_weight[np.newaxis, :]
    return SurfaceCells(
        np.full(mu_grid.size, field),
        cosine_grid.ravel(),
        mu_grid.ravel(),
        weight.ravel() / np.sum(weight),
        (field, field), True,
        None if azimuth is None else np.broadcast_to(azimuth, mu_grid.shape).ravel().copy(),
    )


def _sky_position_angle(angle_deg: float, signed_geometry: bool) -> float:
    angle = float(angle_deg)
    if not np.isfinite(angle):
        raise ValueError("sky_position_angle_deg must be finite")
    if angle != 0.0 and not signed_geometry:
        raise ValueError("sky_position_angle_deg requires signed_geometry=True")
    return float(np.deg2rad(angle % 360.0))


def dipole_surface_cells(
    field_strength_megagauss: float,
    *,
    field_strength_definition: Literal["visible-mean", "dipole-polar"] = "dipole-polar",
    inclination_deg: float = 60.0,
    offset_vector_radius: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_mu: int | None = None,
    n_azimuth: int | None = None,
    n_field_bins: int | None = 21,
    signed_geometry: bool = False,
    sky_position_angle_deg: float = 0.0,
) -> SurfaceCells:
    """Discretize an offset dipole over the visible disk.

    ``offset_vector_radius = (ax, ay, az)`` displaces the dipole in stellar
    radii in the magnetic-axis frame of Vera-Rueda & Rohrmann (2024): z along
    the dipole axis, the line of sight in the x--z plane.  Hardy et al.
    (2023) axial offsets are ``(0, 0, az)``.  ``dipole-polar`` scales the
    field so that an undisplaced dipole has that polar field; ``visible-mean``
    instead fixes the projected-area mean modulus.

    The surface integral uses Gauss--Legendre ``mu`` nodes and uniform
    azimuths. Defaults start at 8 by 16 and refine as the dipole approaches
    the surface. Explicit node counts are honored. With ``n_field_bins``
    the cells are compressed into bins of
    equal projected weight in field modulus, each keeping its weighted mean
    field, rms field--ray cosine and mean limb cosine (a J0732 test differed
    from 128 uncompressed cells by 0.7 percent RMS).  ``None`` keeps every
    cell. Compression never merges cells across the 1-MG atomic boundary.
    Continuous field bounds are retained independently: exact for axial
    offsets, conservative for transverse offsets.
    ``signed_geometry=True`` requires ``n_field_bins=None`` and retains
    field polarity and azimuth. ``sky_position_angle_deg`` rotates this
    complete field map counterclockwise facing the source.
    """

    field = _validate_field(field_strength_megagauss)
    sky_angle = _sky_position_angle(sky_position_angle_deg, signed_geometry)
    if signed_geometry and n_field_bins is not None:
        raise ValueError("signed_geometry requires n_field_bins=None; polarized compression is unsupported")
    inclination = float(inclination_deg)
    if not np.isfinite(inclination) or not 0.0 <= inclination <= 180.0:
        raise ValueError("inclination_deg must lie between 0 and 180 degrees")
    offset = np.asarray(offset_vector_radius, dtype=np.float64)
    if offset.shape != (3,) or np.any(~np.isfinite(offset)) or np.linalg.norm(offset) >= 0.8:
        raise ValueError("offset_vector_radius must be three finite values with modulus < 0.8")
    if field_strength_definition not in ("visible-mean", "dipole-polar"):
        raise ValueError("field_strength_definition must be 'visible-mean' or 'dipole-polar'")
    distance_scale = 1.0 - float(np.linalg.norm(offset))
    n_mu = int(np.ceil(8 / distance_scale)) if n_mu is None else n_mu
    n_azimuth = int(np.ceil(16 / distance_scale)) if n_azimuth is None else n_azimuth
    if n_mu < 2 or n_azimuth < 4 or (n_field_bins is not None and n_field_bins < 1):
        raise ValueError("disk quadrature requires n_mu>=2, n_azimuth>=4, n_field_bins>=1")

    nodes, node_weights = np.polynomial.legendre.leggauss(int(n_mu))
    mu = 0.5 * (nodes + 1.0)
    azimuth = 2.0 * PI * (np.arange(int(n_azimuth)) + 0.5) / int(n_azimuth)
    mu_grid, azimuth_grid = np.meshgrid(mu, azimuth, indexing="ij")
    radial = np.sqrt(np.maximum(0.0, 1.0 - mu_grid**2))
    position = np.stack(
        (radial * np.cos(azimuth_grid), radial * np.sin(azimuth_grid), mu_grid), axis=-1
    )
    tilt = np.deg2rad(inclination)
    axis = np.asarray((np.sin(tilt), 0.0, np.cos(tilt)))
    x_axis = np.asarray((np.cos(tilt), 0.0, -np.sin(tilt)))
    y_axis = np.asarray((0.0, 1.0, 0.0))
    center = offset[0] * x_axis + offset[1] * y_axis + offset[2] * axis
    bounds, bounds_exact = _dipole_field_bounds(offset, center, tilt)
    displacement = position - center
    distance = np.linalg.norm(displacement, axis=-1)
    direction = displacement / distance[..., np.newaxis]
    projection = np.sum(direction * axis, axis=-1)
    # Unit polar field for an undisplaced dipole (pole 1, equator 1/2).
    vector = (
        0.5
        * (3.0 * projection[..., np.newaxis] * direction - axis)
        / distance[..., np.newaxis] ** 3
    )
    modulus = np.linalg.norm(vector, axis=-1)
    cosine = np.clip(vector[..., 2] / modulus, -1.0, 1.0)
    weight = mu_grid * (0.5 * node_weights)[:, np.newaxis]
    weight = weight / np.sum(weight)
    if field_strength_definition == "visible-mean":
        scale = field / float(np.sum(weight * modulus))
    else:
        scale = field
    modulus = modulus * scale
    bounds = (bounds[0] * scale, bounds[1] * scale)

    flat_field = modulus.ravel()
    flat_cosine = cosine.ravel() if signed_geometry else np.abs(cosine.ravel())
    flat_mu = mu_grid.ravel()
    flat_weight = weight.ravel()
    if n_field_bins is None:
        return SurfaceCells(
            flat_field, flat_cosine, flat_mu, flat_weight, bounds, bounds_exact,
            (np.arctan2(vector[..., 1], vector[..., 0]).ravel() + sky_angle)
            if signed_geometry else None,
        )
    order = np.argsort(flat_field, kind="stable")
    cumulative = np.cumsum(flat_weight[order])
    bins = np.minimum((cumulative * n_field_bins).astype(int), n_field_bins - 1)
    fields, cosines, mus, weights = [], [], [], []
    # Preserve weak and strong regions even if a small polar cap would fit
    # inside one equal-weight bin. The extra split adds at most one cell.
    group = 2 * bins + (flat_field[order] > WEAK_FIELD_MAXIMUM_MEGAGAUSS)
    for index in np.unique(group):
        selected = order[group == index]
        if selected.size == 0:
            continue
        w = flat_weight[selected]
        total = float(np.sum(w))
        fields.append(float(np.sum(w * flat_field[selected]) / total))
        cosines.append(float(np.sqrt(np.sum(w * flat_cosine[selected] ** 2) / total)))
        mus.append(float(np.sum(w * flat_mu[selected]) / total))
        weights.append(total)
    weights_array = np.asarray(weights)
    return SurfaceCells(
        np.asarray(fields),
        np.asarray(cosines),
        np.asarray(mus),
        weights_array / np.sum(weights_array),
        bounds, bounds_exact,
    )


MAXIMUM_DRIFT_RESOLVED_FIELD_BINS = 4096


def balmer_component_drift_rate(
    field_strength_megagauss: ArrayLike,
    wavelength_range_angstrom: tuple[float, float],
    transitions: H2dbTransitionDatabase | None,
    *,
    maximum_upper_level: int = MAXIMUM_H2DB_BALMER_UPPER_LEVEL,
    minimum_relative_strength: float = 0.01,
    finite_nuclear_mass: bool = False,
    intrashell_lines: bool = False,
    paschen_brackett_transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]] | None = None,
) -> FloatArray:
    """Return the fastest component drift ``max |d lambda / dB|`` in A/MG.

    At each field of an increasing grid, the maximum is taken over Balmer
    components whose center lies in ``wavelength_range_angstrom`` and whose
    dipole-strength proxy ``E d`` is at least ``minimum_relative_strength`` of
    the strongest component of the same line. H2db tracks are interpolated
    linearly in field, as in :meth:`H2dbTransition.values_at_field`, and
    differentiated on the supplied grid. Without H2db data (or below its
    lowest tabulated field) the normal-triplet drift
    ``lambda^2 e / (4 pi m_e c^2)`` is used. Lower-state Boltzmann factors are
    omitted: they only select which components are counted. With finite
    nuclear mass, the wavelength calculation uses the same corrected H2db
    positions as synthesis. The strength proxy still uses the physical field.
    ``intrashell_lines`` adds the n=2 -> 2 components as one more group, at
    the positions of :meth:`H2dbTransitionDatabase.intrashell_components`;
    ``paschen_brackett_transitions`` adds each n=3, 4 line as a group.
    """

    from .magnetic_atomic import (
        _RYDBERG_ENERGY_ERG, H2DB_REFERENCE_FIELD_MEGAGAUSS, _finite_mass_balmer_terms,
    )

    field = np.asarray(field_strength_megagauss, dtype=np.float64)
    if (field.ndim != 1 or field.size < 2 or np.any(~np.isfinite(field))
            or np.any(np.diff(field) <= 0.0) or field[0] < 0.0):
        raise ValueError("field_strength_megagauss must be an increasing nonnegative grid")
    lower, upper = (float(value) for value in wavelength_range_angstrom)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower < 0.0 or upper <= lower:
        raise ValueError("wavelength range must be finite, nonnegative and increasing")
    if not np.isfinite(minimum_relative_strength) or not 0.0 <= minimum_relative_strength <= 1.0:
        raise ValueError("minimum_relative_strength must lie between zero and one")
    linear_per_megagauss = LINEAR_ZEEMAN_FREQUENCY_HZ_PER_GAUSS * 1.0e6 / LIGHT_SPEED * 1.0e-8
    triplet = max(
        (
            line.wavelength_vacuum_angstrom**2 * linear_per_megagauss
            for line in BALMER_LINES
            if line.upper_level <= maximum_upper_level
            and lower <= line.wavelength_vacuum_angstrom <= upper
        ),
        default=0.0,
    )
    drift = np.full(field.size, triplet)
    if transitions is None:
        return drift
    floor = max(
        t.beta[0] for group in transitions.transitions_by_upper_level.values() for t in group
    ) * H2DB_REFERENCE_FIELD_MEGAGAUSS
    tabulated = field >= floor
    if np.count_nonzero(tabulated) < 2:
        return drift
    beta = field[tabulated] / H2DB_REFERENCE_FIELD_MEGAGAUSS
    if finite_nuclear_mass:
        table_field, proton_cyclotron = _finite_mass_balmer_terms(field[tabulated])
        table_beta = table_field / H2DB_REFERENCE_FIELD_MEGAGAUSS
    # Each group: its transitions and the wavelength (A) times energy (Ry).
    groups = [
        (transitions.transitions_by_upper_level[line.upper_level],
         line.wavelength_vacuum_angstrom * (0.25 - 1.0 / line.upper_level**2))
        for line in BALMER_LINES
        if line.upper_level <= maximum_upper_level
        and line.upper_level in transitions.transitions_by_upper_level
    ]
    if intrashell_lines and transitions.intrashell_transitions:
        groups.append((transitions.intrashell_transitions, 1.0e8 * PLANCK * LIGHT_SPEED / _RYDBERG_ENERGY_ERG))
    for group in (paschen_brackett_transitions or {}).values():
        groups.append((group, 1.0e8 * PLANCK * LIGHT_SPEED / _RYDBERG_ENERGY_ERG))
    strong_drift = np.zeros(beta.size)
    for group, wavelength_energy in groups:
        wavelengths, proxies = [], []
        for transition in group:
            inside = (beta >= transition.beta[0]) & (beta <= transition.beta[-1])
            energy = np.interp(beta, transition.beta, transition.transition_energy_rydberg)
            line_energy = energy
            if finite_nuclear_mass:
                inside &= table_beta <= transition.beta[-1]
                line_energy = (
                    np.interp(table_beta, transition.beta, transition.transition_energy_rydberg)
                    - proton_cyclotron * transition.delta_m
                )
            finite = np.isfinite(transition.dipole_strength)
            dipole = (
                np.interp(beta, transition.beta[finite], transition.dipole_strength[finite])
                if np.count_nonzero(finite) >= 2
                else np.zeros(beta.size)
            )
            valid = inside & (line_energy > 0.0)
            safe_energy = np.where(valid, line_energy, 1.0)
            wavelength = wavelength_energy / safe_energy
            wavelengths.append(np.where(valid, wavelength, np.nan))
            proxies.append(np.where(valid, np.maximum(0.0, energy * dipole), 0.0))
        wavelength = np.asarray(wavelengths)
        proxy = np.asarray(proxies)
        strongest = np.max(proxy, axis=0)
        rate = np.abs(np.gradient(wavelength, field[tabulated], axis=1))
        counted = (
            (proxy >= minimum_relative_strength * strongest[np.newaxis, :])
            & (proxy > 0.0)
            & (wavelength >= lower)
            & (wavelength <= upper)
            & np.isfinite(rate)
        )
        if np.any(counted):
            strong_drift = np.maximum(strong_drift, np.max(np.where(counted, rate, 0.0), axis=0))
    drift[tabulated] = strong_drift
    return drift


def drift_resolved_field_edges(
    field_bounds_megagauss: tuple[float, float],
    drift_rate: Callable[[FloatArray], ArrayLike],
    tolerance_angstrom: float,
    *,
    n_field_samples: int = 4001,
) -> FloatArray:
    """Field-bin edges at equal increments of accumulated component drift.

    ``drift_rate(field_grid)`` returns ``max |d lambda/dB|`` (A/MG). Edges are
    placed where ``s(B) = int |d lambda/dB| dB`` crosses multiples of at most
    ``tolerance_angstrom``, so no counted component moves farther than the
    tolerance across a bin on this sampled estimate. This is not a bound on
    flux error or on tracks excluded by the component screen. The 1-MG
    boundary is always an edge. Excessive requests fail rather than coarsen.
    """

    tolerance = float(tolerance_angstrom)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance_angstrom must be finite and positive")
    lower, upper = (float(value) for value in field_bounds_megagauss)
    if not (np.isfinite(lower) and np.isfinite(upper)) or lower < 0.0 or upper < lower:
        raise ValueError("field bounds must be finite, nonnegative and ordered")
    if upper == lower:
        return np.asarray([lower, upper])
    if not np.isfinite(n_field_samples) or int(n_field_samples) != n_field_samples or n_field_samples < 2:
        raise ValueError("n_field_samples must be an integer of at least two")
    grid = np.linspace(lower, upper, int(n_field_samples))
    rate = np.asarray(drift_rate(grid), dtype=np.float64)
    if rate.shape != grid.shape or np.any(~np.isfinite(rate)) or np.any(rate < 0.0):
        raise ValueError("drift_rate must return finite nonnegative values on the grid")
    accumulated = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(grid))))
    # The relative guard keeps an exact multiple from gaining a round-off bin.
    required = accumulated[-1] / tolerance
    if not np.isfinite(required) or required > MAXIMUM_DRIFT_RESOLVED_FIELD_BINS:
        raise ValueError(
            f"drift resolution requires more than {MAXIMUM_DRIFT_RESOLVED_FIELD_BINS} "
            "field intervals; choose a larger drift tolerance"
        )
    count = max(1, int(np.ceil(required * (1.0 - 1.0e-12))))
    if accumulated[-1] > 0.0:
        targets = np.linspace(0.0, accumulated[-1], count + 1)[1:-1]
        # Invert the monotone accumulated drift; flat (zero-drift) stretches
        # need no interior edge.
        inner = np.interp(targets, accumulated, grid)
    else:
        inner = np.zeros(0)
    edges = np.unique(np.concatenate(([lower], inner, [upper])))
    if lower < WEAK_FIELD_MAXIMUM_MEGAGAUSS < upper:
        edges = np.unique(np.concatenate((edges, [WEAK_FIELD_MAXIMUM_MEGAGAUSS])))
    return edges


def field_binned_surface_cells(
    cells: SurfaceCells,
    edges_megagauss: ArrayLike,
    *,
    n_limb_bins: int = 1,
) -> SurfaceCells:
    """Compress surface cells into the supplied field intervals.

    Each nonempty field interval uses its weighted mean field. Optionally
    subdivide it into ``n_limb_bins`` intervals in limb cosine, preserving
    each subgroup's weight, mean limb cosine and rms field--ray cosine.
    Subgroups share exactly the same field so consecutive rays reuse the
    local opacity and source calculation in the spectrum synthesizer.
    """

    if cells.field_azimuth_rad is not None:
        raise ValueError("polarized surface cells cannot use intensity-only field compression")
    edges = np.asarray(edges_megagauss, dtype=np.float64)
    if (edges.ndim != 1 or edges.size < 2 or np.any(~np.isfinite(edges))
            or np.any(np.diff(edges) <= 0.0)):
        raise ValueError("edges_megagauss must be strictly increasing")
    if (not np.isfinite(n_limb_bins) or int(n_limb_bins) != n_limb_bins
            or not 1 <= n_limb_bins <= 64):
        raise ValueError("n_limb_bins must be an integer between 1 and 64")
    n_limb_bins = int(n_limb_bins)
    field = cells.field_strength_megagauss
    if np.any(field < edges[0]) or np.any(field > edges[-1]):
        raise ValueError("edges_megagauss must cover every surface field")
    index = np.clip(np.searchsorted(edges, field, side="right") - 1, 0, edges.size - 2)
    # As in the default compression, never merge B<=1 MG with B>1 MG,
    # including cells that lie exactly on the boundary.
    index = 2 * index + (field > WEAK_FIELD_MAXIMUM_MEGAGAUSS)
    field_weight = np.bincount(index, weights=cells.projected_weight)
    mean_field = np.divide(
        np.bincount(index, weights=cells.projected_weight * field),
        field_weight, out=np.zeros_like(field_weight), where=field_weight > 0.0,
    )
    limb = np.minimum((cells.ray_mu * n_limb_bins).astype(int), n_limb_bins - 1)
    group = index * n_limb_bins + limb
    weight = np.bincount(group, weights=cells.projected_weight)
    occupied = np.flatnonzero(weight > 0.0)
    weights_array = weight[occupied]
    mus = np.bincount(group, weights=cells.projected_weight * cells.ray_mu)[occupied] / weights_array
    cosines = np.sqrt(
        np.bincount(group, weights=cells.projected_weight * cells.field_ray_cosine**2)[occupied]
        / weights_array
    )
    return SurfaceCells(
        mean_field[occupied // n_limb_bins],
        cosines,
        mus,
        weights_array / np.sum(weights_array),
        cells.field_bounds_megagauss,
        cells.field_bounds_exact,
    )


# ---------------------------------------------------------------------------
# Emergent spectrum


@dataclass(frozen=True)
class MagneticPhysics:
    """Atomic data and switches for one magnetic synthesis or structure."""

    transitions: H2dbTransitionDatabase | None
    energies: H2dbEnergyDatabase | None
    include_rwa_photoionization: bool = True
    include_magnetic_eos: bool = True
    include_centered_motion: bool = True
    include_molecular_absorption: bool = False
    h2_h2_cia_table: H2H2CollisionInducedAbsorptionTable | None = None
    # A disk model selects this once from its maximum visible field.
    line_regime: Literal["linear-zeeman", "h2db"] | None = None
    # H2db component positions for a finite proton mass (balmer_components).
    include_finite_nuclear_mass: bool = False
    # n=2 -> 2 components with absolute strengths (h2db_intrashell_manifolds).
    include_intrashell_lines: bool = False
    # Set for the motional Stark kernel (DAHConfig.balmer_line_broadening).
    motional_stark_table: MotionalStarkTable | None = None
    motional_scale: float = 1.0
    # n=3, 4 components (h2db_paschen_brackett_manifolds); None = off.
    paschen_brackett_transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]] | None = None
    # Lyman components 1s0 -> n=2..4 (lyman_manifolds); None = off.
    lyman_transitions: dict[tuple[int, int], tuple[H2dbTransition, ...]] | None = None
    # Magneto-ionic free electrons with the cyclotron resonance (opt-in).
    include_cyclotron_absorption: bool = False
    # The polarization absorbed by electrons moving along the field, in that resonance.
    include_cyclotron_electron_motion: bool = False

    def regime(self, maximum_field_megagauss: float) -> str:
        if self.line_regime is not None:
            return self.line_regime
        return (
            "linear-zeeman"
            if maximum_field_megagauss <= WEAK_FIELD_MAXIMUM_MEGAGAUSS
            else "h2db"
        )


def _line_manifolds(
    atmosphere: Atmosphere,
    wavelength: FloatArray,
    field: float,
    physics: MagneticPhysics,
    regime: str,
    cache: dict[str, object],
    dispersion: bool,
) -> tuple[PolarizedOpacity, PolarizedOpacity | None]:
    """Line manifolds (and optional dispersion) from cached line templates."""

    key = (regime, dispersion)
    templates = cache.get(key)
    if templates is None:
        templates = _kurucz_griem_templates(
            atmosphere,
            22 if regime == "linear-zeeman" else MAXIMUM_H2DB_BALMER_UPPER_LEVEL,
            dispersion,
        )
        cache[key] = templates
    result = _balmer_manifolds(atmosphere, wavelength, field, physics, regime, templates, dispersion)
    return result if dispersion else (result, None)  # type: ignore[return-value]


def _balmer_manifolds(
    atmosphere: Atmosphere,
    wavelength: FloatArray,
    field: float,
    physics: MagneticPhysics,
    regime: str,
    templates: dict[int, BalmerLineTemplate],
    dispersion: bool,
) -> PolarizedOpacity | tuple[PolarizedOpacity, PolarizedOpacity]:
    """Balmer manifolds of one field from templates."""

    # A B = 0 cell (a null point of a caller's map in the H2db regime) takes
    # the unsplit zero-field lines of the same templates: the B -> 0 limit of
    # the H2db manifolds, which H2db itself does not tabulate.
    if regime == "linear-zeeman" or field == 0.0:
        return weak_field_balmer_manifolds(
            atmosphere, wavelength, field, templates=templates, dispersion=dispersion
        )
    if physics.transitions is None:
        raise ValueError("fields above 1 MG require the H2db transition database")
    return h2db_balmer_manifolds(
        atmosphere, wavelength, field, physics.transitions,
        templates=templates, dispersion=dispersion,
        finite_nuclear_mass=physics.include_finite_nuclear_mass,
        motional_stark_table=physics.motional_stark_table,
        motional_scale=physics.motional_scale,
    )


def _local_atmosphere(
    atmosphere: Atmosphere, field: float, physics: MagneticPhysics, regime: str
) -> Atmosphere:
    if not physics.include_magnetic_eos or regime != "h2db":
        return atmosphere
    from .magnetic_eos import atmosphere_with_magnetic_hydrogen_eos

    if physics.energies is None:
        raise ValueError("the magnetic EOS requires the H2db energy database")
    # A null cell is remapped too; this routine uses the ordinary EOS at B=0.
    return atmosphere_with_magnetic_hydrogen_eos(
        atmosphere,
        field,
        physics.energies,
        include_centered_motion=physics.include_centered_motion,
    )


def _population_scale(reference: Atmosphere, local: Atmosphere, level: int = 2) -> FloatArray:
    """Local/reference population per gram of shell ``level`` (Balmer: n=2)."""

    if local is reference:
        return np.ones(reference.n_depth)
    from .opacity import _atmosphere_level_distribution

    reference_n = _atmosphere_level_distribution(reference, max(level, 2)).population_density[..., level - 1]
    local_n = _atmosphere_level_distribution(local, max(level, 2)).population_density[..., level - 1]
    return (local_n / local.mass_density) / (reference_n / reference.mass_density)


def _validate_surface_cells(cells: SurfaceCells, *, require_azimuth: bool = False) -> None:
    """Validate a user-supplied quadrature before any atmosphere or transfer work."""

    if not isinstance(cells, SurfaceCells):
        raise TypeError("surface_cells must be a SurfaceCells instance")
    if require_azimuth and cells.field_azimuth_rad is None:
        raise ValueError("return_stokes requires signed cells with field_azimuth_rad")
    values = [
        cells.field_strength_megagauss, cells.field_ray_cosine, cells.ray_mu,
        cells.projected_weight,
    ]
    if cells.field_azimuth_rad is not None:
        values.append(cells.field_azimuth_rad)
    if any(np.iscomplexobj(x) for x in values):
        raise ValueError("surface cell arrays must be real")
    try:
        arrays = [np.asarray(x, dtype=np.float64) for x in values]
    except (TypeError, ValueError) as error:
        raise ValueError("surface cell arrays must be real numeric arrays") from error
    if (any(x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)) for x in arrays)
            or any(x.shape != arrays[0].shape for x in arrays)):
        raise ValueError("surface cell arrays must be finite, nonempty, matching 1D arrays")
    field, cosine, mu, weight = arrays[:4]
    if (np.any(field < 0.0) or np.any(np.abs(cosine) > 1.0)
            or np.any(mu <= 0.0) or np.any(mu > 1.0) or np.any(weight < 0.0)
            or not np.isclose(np.sum(weight), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("surface cells require B>=0, |cos|<=1, 0<mu<=1 and normalized nonnegative weights")
    if cells.field_bounds_megagauss is not None:
        bounds = np.asarray(cells.field_bounds_megagauss)
        if (bounds.shape != (2,) or not np.all(np.isfinite(bounds))
                or bounds[0] < 0.0 or bounds[1] < bounds[0]
                or np.min(field) < bounds[0] * (1 - 1e-12)
                or np.max(field) > bounds[1] * (1 + 1e-12)):
            raise ValueError("field bounds must contain all polarized cell fields")


def _validate_stokes_cells(cells: SurfaceCells) -> None:
    """Reject ambiguous or unphysical geometry before polarized synthesis."""

    _validate_surface_cells(cells, require_azimuth=True)


def _observer_polarization(q, u, v, azimuth):
    """Convert native ray-plane QUV to the declared optical observer basis.

    At chi=0 the standard red-minus-blue eta_V and rho_V are opposite to
    OpenWD's native coefficients. T=diag(1,1,-1,-1) maps the entire native
    transfer equation, including emission, to that convention; flipping V
    alone would miss the magneto-optical U sign. Then rotate the local axis
    at chi into the sky basis (inverse of an axes rotation by chi).
    See Piskunov & Kochukhov 2002, Eqs. 6-7, and Landi et al. 2007, Eq. 9.
    """

    c, s = np.cos(2.0 * azimuth), np.sin(2.0 * azimuth)
    return c * q + s * u, s * q - c * u, -v


def synthesize_magnetic_hydrogen_spectrum(
    atmosphere: Atmosphere,
    wavelength_angstrom: ArrayLike,
    cells: SurfaceCells,
    physics: MagneticPhysics,
    *,
    polarized_transfer: PolarizedTransfer = "full-stokes-iquv",
    n_angle: int = 4,
    progress: object | None = None,
    return_stokes: bool = False,
) -> Spectrum:
    """Return the disk-integrated Stokes-I surface flux of a DAH.

    Each surface cell uses the local-field chemical equilibrium on the shared
    ``T(P)`` structure (above 1 MG, when enabled), its own Balmer manifolds
    and RWA continuum, an exact coherent-scattering
    source for its angle-averaged opacity, and one ray at its limb cosine and
    field--ray angle.  Zero-field Stark kernels are computed once on the
    shared structure and rescaled by the local n=2 population per gram.
    Their widths retain the reference charged-particle density; local
    density differences can reach several percent for cool magnetic stars.
    With ``return_stokes=True`` signed cells with azimuths are required;
    return a ``StokesSpectrum`` in the optical observer convention. The
    formal solver's native local U/V signs are converted before sky rotation.
    """

    from ._spectrum_source import solve_spectrum_source
    from .opacity import (
        electron_scattering_mass_coefficient,
        hydrogen_rayleigh_scattering_mass_coefficient,
        optical_depth_from_mass_opacity,
    )
    from .radiative_transfer import (
        emergent_specific_intensity,
        emergent_stokes_specific_intensity,
    )
    from .spectrum import planck_lambda_angstrom

    wavelength = _validate_grid(wavelength_angstrom)
    lower, upper = DAH_WAVELENGTH_RANGE_ANGSTROM
    if wavelength[0] < lower or wavelength[-1] > upper:
        raise ValueError(f"DAH synthesis supports {lower:g}--{upper:g} A")
    if polarized_transfer not in ("full-stokes-iquv", "scalar-stokes-i"):
        raise ValueError("polarized_transfer must be 'full-stokes-iquv' or 'scalar-stokes-i'")
    polarized = polarized_transfer == "full-stokes-iquv"
    if return_stokes:
        if not polarized:
            raise ValueError("return_stokes requires polarized_transfer='full-stokes-iquv'")
        _validate_stokes_cells(cells)
    polarization_flux = np.zeros((3, wavelength.size)) if return_stokes else None
    regime = physics.regime(cells.maximum_field_megagauss)
    cache: dict[str, object] = {}
    flux = np.zeros(wavelength.size)
    continuum_flux = np.zeros(wavelength.size)
    # Cells sharing a field (uniform geometry) share every local opacity.
    field_cache: dict[float, tuple] = {}
    for cell in range(cells.projected_weight.size):
        field = float(cells.field_strength_megagauss[cell])
        cosine = float(cells.field_ray_cosine[cell])
        mu = float(cells.ray_mu[cell])
        if field not in field_cache:
            local = _local_atmosphere(atmosphere, field, physics, regime)
            lines, line_dispersion = _line_manifolds(
                atmosphere, wavelength, field, physics, regime, cache,
                polarized and field > 0.0,
            )
            population = _population_scale(atmosphere, local)[np.newaxis, :]
            lines = lines.scaled(population)
            if line_dispersion is not None:
                line_dispersion = line_dispersion.scaled(population)
            if physics.include_intrashell_lines and regime == "h2db" and field > 0.0:
                if physics.transitions is None:
                    raise ValueError("n=2 -> 2 lines require the H2db transition database")
                intrashell = h2db_intrashell_manifolds(
                    local, wavelength, field, physics.transitions,
                    dispersion=line_dispersion is not None,
                    finite_nuclear_mass=physics.include_finite_nuclear_mass,
                )
                if line_dispersion is None:
                    lines = lines + intrashell
                else:
                    lines, line_dispersion = lines + intrashell[0], line_dispersion + intrashell[1]
            if physics.paschen_brackett_transitions is not None and regime == "h2db" and field > 0.0:
                key = ("paschen-brackett", line_dispersion is not None)
                if key not in cache:
                    cache[key] = _paschen_brackett_templates(atmosphere, line_dispersion is not None)
                extra = h2db_paschen_brackett_manifolds(
                    atmosphere, wavelength, field, physics.paschen_brackett_transitions,
                    physics.energies,  # type: ignore[arg-type]
                    local=local, templates=cache[key], dispersion=line_dispersion is not None,
                    finite_nuclear_mass=physics.include_finite_nuclear_mass,
                )
                if line_dispersion is None:
                    lines = lines + extra
                else:
                    lines, line_dispersion = lines + extra[0], line_dispersion + extra[1]
            if physics.lyman_transitions is not None and regime == "h2db" and field > 0.0:
                key = ("lyman", line_dispersion is not None)
                if key not in cache:
                    cache[key] = _lyman_templates(atmosphere, line_dispersion is not None)
                extra = lyman_manifolds(
                    atmosphere, wavelength, field, physics.lyman_transitions,
                    local=local, templates=cache[key], dispersion=line_dispersion is not None,
                    finite_nuclear_mass=physics.include_finite_nuclear_mass,
                )
                if line_dispersion is None:
                    lines = lines + extra
                else:
                    lines, line_dispersion = lines + extra[0], line_dispersion + extra[1]
            unpolarized, rwa = magnetic_continuum(
                local,
                wavelength,
                field,
                physics.energies,
                include_rwa_photoionization=(
                    physics.include_rwa_photoionization and regime == "h2db"
                ),
                include_molecular_absorption=physics.include_molecular_absorption,
                h2_h2_cia_table=physics.h2_h2_cia_table,
                include_centered_motion=physics.include_centered_motion,
            )
            continuum_dispersion = (
                rwa_dispersion(
                    local, wavelength, field, physics.energies,  # type: ignore[arg-type]
                    include_centered_motion=physics.include_centered_motion,
                )
                if polarized and physics.include_rwa_photoionization and regime == "h2db" and field > 0.0
                else None
            )
            rwa_enabled = physics.include_rwa_photoionization and regime == "h2db"
            # Full spectrum first, then the same continuum without the
            # Balmer manifolds (RWA and dispersion retained).
            polarized_variants = (
                (lines + rwa if rwa_enabled else lines,
                 None if line_dispersion is None else (
                     line_dispersion if continuum_dispersion is None
                     else line_dispersion + continuum_dispersion)),
                (rwa if rwa_enabled else PolarizedOpacity.zeros(lines.isotropic().shape),
                 continuum_dispersion),
            )
            # Free electrons: with a field their free-free absorption and
            # Thomson scattering become the magneto-ionic mode coefficients,
            # replacing the zero-field values in the continuum.
            include_cyclotron = physics.include_cyclotron_absorption and field > 0.0
            rayleigh = hydrogen_rayleigh_scattering_mass_coefficient(local, wavelength)
            if include_cyclotron:
                unpolarized = unpolarized - hydrogen_free_free_mass_absorption_coefficient(
                    local, wavelength
                )
                scattering = rayleigh
                free_absorption, free_scattering = isotropic_free_electron_opacity(
                    local, wavelength, field,
                    angular_quadrature_order=CYCLOTRON_ANGULAR_NODES,
                )
            else:
                scattering = electron_scattering_mass_coefficient(local)[np.newaxis, :] + rayleigh
                free_absorption = free_scattering = 0.0
            planck = np.ascontiguousarray(
                planck_lambda_angstrom(
                    wavelength[:, np.newaxis], local.temperature[np.newaxis, :]
                )
            )
            variants = []
            for polarized_opacity, dispersion in polarized_variants:
                thermal_isotropic = unpolarized + polarized_opacity.isotropic() + free_absorption
                isotropic_scattering = scattering + free_scattering
                depth = optical_depth_from_mass_opacity(
                    local.column_mass, thermal_isotropic + isotropic_scattering
                )
                _, radiation, _ = solve_spectrum_source(
                    depth,
                    planck,
                    thermal_isotropic,
                    isotropic_scattering,
                    wavelength=wavelength,
                    n_angle=n_angle,
                    discretization="formal-linear",
                )
                variants.append((polarized_opacity, dispersion, radiation.mean_intensity))
            field_cache.clear()
            field_cache[field] = (
                local,
                unpolarized,
                scattering,
                planck,
                variants,
                include_cyclotron,
            )
        (
            local,
            unpolarized,
            scattering,
            planck,
            variants,
            include_cyclotron,
        ) = field_cache[field]
        if include_cyclotron:
            free = magnetized_free_electron_manifolds(
                local, wavelength, field, cosine,
                moving_electrons=physics.include_cyclotron_electron_motion,
            )
        for variant, (polarized_opacity, dispersion, mean_intensity) in enumerate(variants):
            eta_i, eta_q, eta_v = polarized_opacity.stokes(cosine)
            eta_i = eta_i + unpolarized
            rho_q = np.zeros_like(eta_i)
            rho_v = np.zeros_like(eta_i)
            if dispersion is not None:
                _, rho_q, rho_v = dispersion.stokes(cosine)
            thermal_q, thermal_v = eta_q, eta_v
            ray_scattering = scattering
            scattered_q = scattered_v = 0.0
            if include_cyclotron:
                a_i, a_q, a_v = PolarizedOpacity(*free.absorption).stokes(cosine)
                s_i, s_q, s_v = PolarizedOpacity(*free.scattering).stokes(cosine)
                # Extinction carries both parts with their dichroism; the thermal
                # part emits B. Project the scalar mean intensity J into the
                # outgoing polarization of the scattered radiation. This coherent
                # source neglects the angular and polarization dependence of the
                # incoming radiation.
                eta_i = eta_i + a_i
                eta_q = eta_q + a_q + s_q
                eta_v = eta_v + a_v + s_v
                thermal_q = thermal_q + a_q
                thermal_v = thermal_v + a_v
                ray_scattering = scattering + s_i
                scattered_q, scattered_v = s_q, s_v
                if polarized:
                    _, d_q, d_v = PolarizedOpacity(*free.dispersion).stokes(cosine)
                    rho_q = rho_q + d_q
                    rho_v = rho_v + d_v
            extinction = eta_i + ray_scattering
            emission_i = eta_i * planck + ray_scattering * mean_intensity
            source = emission_i / extinction
            if polarized:
                emission = np.zeros(extinction.shape + (4,))
                emission[..., 0] = emission_i
                emission[..., 1] = thermal_q * planck + scattered_q * mean_intensity
                emission[..., 3] = thermal_v * planck + scattered_v * mean_intensity
                stokes = emergent_stokes_specific_intensity(
                    local.column_mass,
                    extinction,
                    eta_q,
                    eta_v,
                    rho_q,
                    rho_v,
                    source,
                    mu,
                    emission_stokes=emission,
                    formal_solver="delo-linear",
                )
                intensity = stokes.i
            else:
                intensity = emergent_specific_intensity(
                    optical_depth_from_mass_opacity(local.column_mass, extinction),
                    source,
                    mu,
                )
            if variant == 1:
                continuum_flux += cells.projected_weight[cell] * PI * intensity
                continue
            flux += cells.projected_weight[cell] * PI * intensity
            if return_stokes:
                q, u, v = _observer_polarization(
                    stokes.q, stokes.u, stokes.v, float(cells.field_azimuth_rad[cell])
                )
                polarization_flux += cells.projected_weight[cell] * PI * np.asarray((q, u, v))
        if callable(progress):
            progress(cell + 1, cells.projected_weight.size)
    spectrum = Spectrum(
        wavelength,
        flux,
        {
            "wavelength_medium": "vacuum",
            "flux_convention": "surface F_lambda (projected-area sum of Stokes I)",
            "flux_unit": "erg s^-1 cm^-2 Angstrom^-1",
            "magnetic_line_regime": regime,
            "lines": (
                "Halpha-H22 normal linear-Zeeman triplets"
                if regime == "linear-zeeman"
                else "Halpha-H12 H2db components; H13+ omitted"
            ),
            "polarized_transfer": (
                "coupled IQUV, matrix exponential with linear equilibrium source, line and continuum "
                "dichroism and magneto-optical dispersion"
                if polarized
                else "scalar Stokes I with ray-specific pi/sigma opacity"
            ),
            "surface_cells": int(cells.projected_weight.size),
            "surface_field_megagauss": cells.field_strength_megagauss.tolist(),
            "surface_projected_weight": cells.projected_weight.tolist(),
            "magnetic_bound_free": (
                f"stationary-state Rohrmann (2026) RWA through n={RWA_MAXIMUM_LEVEL}"
                if physics.include_rwa_photoionization and regime == "h2db"
                else "ordinary zero-field H I bound-free"
            ),
            "free_electrons": (
                "magneto-ionic free-free absorption, Thomson scattering and "
                "dispersion per circular mode, Doppler-broadened cyclotron "
                "resonance"
                + (" with moving-electron polarization" if physics.include_cyclotron_electron_motion else "")
                if physics.include_cyclotron_absorption
                else "zero-field free-free and Thomson scattering"
            ),
            "surface_chemistry": (
                "local-field magnetic Saha/HM equilibrium on the shared T(P)"
                if physics.include_magnetic_eos and regime == "h2db"
                else "equilibrium of the supplied atmosphere"
            ),
            "combined_stark_zeeman": (
                "frequency-normalized Kurucz/Griem profile translated to each component"
            ),
            "balmer_profile": "kurucz-griem",
            "normalize_balmer_strength": True,
            "continuum_flux": (
                "same cells and polarized transfer without the Balmer "
                "manifolds; magnetic bound-free with its dissolved-level "
                "pseudo-continuum, free-electron opacity, Rayleigh "
                "scattering and continuum dispersion retained"
            ),
        },
        continuum_flux,
    )
    if not return_stokes:
        return spectrum
    metadata = dict(spectrum.metadata)
    metadata.update({
        "stokes_output_revision": "signed-sky-stokes-optical-v1",
        "stokes_convention": "Landi Degl'Innocenti, Bagnulo & Fossati (2007), optical; V positive clockwise facing source",
        "stokes_reference_axis": "observer sky x; azimuth counterclockwise facing source; z toward observer",
        "stokes_native_conversion": "(I,Q,U,V)_local = (I,Q,-U,-V)_native, then rotate local Q/U to sky",
        "surface_field_ray_cosine": cells.field_ray_cosine.tolist(),
        "surface_ray_mu": cells.ray_mu.tolist(),
        "surface_field_azimuth_rad": cells.field_azimuth_rad.tolist(),
        "polarimetry_validated": False,
    })
    return StokesSpectrum(wavelength, flux, metadata, *polarization_flux, continuum_flux)


def cyclotron_structure_wavelengths(field_strength_megagauss: float) -> FloatArray:
    """Mesh resolving the cyclotron resonance of one field for a structure.

    Geometric in detuning from 0.05 A to 2 % of lambda_c on both sides (as in
    the mean-field structure of 4e73b43): the resonance is far narrower than an
    opacity-sampling mesh, and a few arbitrary detunings give a wrong, stiff
    energy exchange.
    """

    field = _validate_field(field_strength_megagauss)
    if field <= 0.0:
        return np.zeros(0)
    center = 2.0 * PI * LIGHT_SPEED**2 * ELECTRON_MASS / (
        ELEMENTARY_CHARGE_ESU * field * 1.0e6
    ) * 1.0e8
    offsets = np.geomspace(0.05, 0.02 * center, 160)
    return np.concatenate((center - offsets[::-1], [center], center + offsets))


def _remember_latest(function: Callable) -> Callable:
    """Keep the result for the latest (atmosphere, wavelength) objects.

    The structure solver asks for the absorption, the scattering and the
    Rosseland mean of one state in separate calls.  Callers must not modify
    the returned arrays.
    """

    latest: list[object] = [None, None, None]

    def remembered(current: Atmosphere, wavelength: FloatArray) -> object:
        if latest[0] is not current or latest[1] is not wavelength:
            latest[:] = current, wavelength, function(current, wavelength)
        return latest[2]

    return remembered


def magnetic_structure_hooks(
    field_strength_megagauss: float,
    physics: MagneticPhysics,
    effective_temperature: float,
) -> dict[str, object]:
    """Opacity and EOS hooks relaxing a structure in one uniform field.

    For :func:`radiative_equilibrium_hydrogen_atmosphere`: the field has an
    unknown (isotropic) direction, so every polarized opacity enters as the
    mean of its three manifolds (``PolarizedOpacity.isotropic``) and the free
    electrons as their angle average.  The physics is that of the synthesis
    at this field: Balmer manifolds (H2db above 1 MG, zero-field Stark
    kernel), the magnetic Saha/HM EOS, the RWA bound-free continuum with its
    dissolved-level pseudo-continuum, and the magneto-ionic free electrons
    (absorption replaces the zero-field free-free, scattering the Thomson
    term) when the cyclotron option is on.  Finite mass, the n = 2 -> 2 and
    n = 3, 4 components and the motional kernel are synthesis-only options.
    Paschen and Brackett lines stay zero-field, and so do the Lyman lines
    unless ``physics.lyman_transitions`` is set.  The mesh adds 10 A
    sampling over the Balmer components and +-4 A at 0.2 A around each, and
    the cyclotron mesh.  Returns keyword arguments for the solver.
    """

    field = _validate_field(field_strength_megagauss)
    regime = physics.regime(field)
    rwa = physics.include_rwa_photoionization and regime == "h2db" and field > 0.0
    cyclotron = physics.include_cyclotron_absorption and field > 0.0
    hooks: dict[str, object] = {"include_series_pseudocontinuum": False}

    if physics.include_magnetic_eos and regime == "h2db":
        from .magnetic_eos import magnetic_hummer_mihalas_hydrogen_lte

        if physics.energies is None:
            raise ValueError("the magnetic EOS requires the H2db energy database")

        def eos(temperature: FloatArray, pressure: FloatArray) -> object:
            return magnetic_hummer_mihalas_hydrogen_lte(
                temperature, pressure, field, physics.energies,  # type: ignore[arg-type]
                include_centered_motion=physics.include_centered_motion,
            )

        hooks["hydrogen_eos_function"] = eos

    @_remember_latest
    def free_electrons(current: Atmosphere, wavelength: FloatArray) -> tuple[FloatArray, FloatArray]:
        return isotropic_free_electron_opacity(
            current, wavelength, field, angular_quadrature_order=CYCLOTRON_ANGULAR_NODES
        )

    def balmer(current: Atmosphere, wavelength: FloatArray) -> FloatArray:
        grid = np.ascontiguousarray(wavelength, dtype=np.float64)
        templates = _kurucz_griem_templates(
            current, 22 if regime == "linear-zeeman" else MAXIMUM_H2DB_BALMER_UPPER_LEVEL, False
        )
        return _balmer_manifolds(current, grid, field, physics, regime, templates, False).isotropic()

    @_remember_latest
    def continuum(current: Atmosphere, wavelength: FloatArray) -> FloatArray:
        grid = np.ascontiguousarray(wavelength, dtype=np.float64)
        unpolarized, bound_free = magnetic_continuum(
            current, grid, field, physics.energies,
            include_rwa_photoionization=rwa,
            include_molecular_absorption=physics.include_molecular_absorption,
            h2_h2_cia_table=physics.h2_h2_cia_table,
            include_centered_motion=physics.include_centered_motion,
        )
        result = unpolarized + bound_free.isotropic()
        if cyclotron:
            absorption, _ = free_electrons(current, wavelength)
            result = result - hydrogen_free_free_mass_absorption_coefficient(current, grid) + absorption
        return np.maximum(result, 0.0)

    hooks["continuum_opacity_function"] = continuum
    hooks["balmer_opacity_function"] = balmer
    if cyclotron:
        from .opacity import electron_scattering_mass_coefficient

        def scattering(current: Atmosphere, wavelength: FloatArray) -> FloatArray:
            _, magnetic = free_electrons(current, wavelength)
            return magnetic - electron_scattering_mass_coefficient(current)[np.newaxis, :]

        hooks["scattering_opacity_function"] = scattering

    extra = [cyclotron_structure_wavelengths(field)] if cyclotron else []
    if physics.lyman_transitions is not None and regime == "h2db" and field > 0.0:

        def lyman(current: Atmosphere, wavelength: FloatArray) -> FloatArray:
            grid = np.ascontiguousarray(wavelength, dtype=np.float64)
            return lyman_manifolds(current, grid, field, physics.lyman_transitions).isotropic()  # type: ignore[arg-type]

        hooks["lyman_opacity_function"] = lyman
        lyman_centers = np.asarray([
            1.0e8 / (109_678.77 * transition.values_at_field(field)[0])
            for group in physics.lyman_transitions.values() for transition in group
            if np.prod(transition.values_at_field(field)[:2]) > 1.0e-3
        ])
        extra.append(np.arange(500.0, 1_900.0, 2.0))
        extra.extend(center + np.arange(-4.0, 4.001, 0.2) for center in lyman_centers)
    if regime == "h2db" and field > 0.0 and physics.transitions is not None:
        temperature = np.asarray([0.8 * float(effective_temperature)])
        centers = np.concatenate([
            physics.transitions.balmer_components(
                line.upper_level, line.wavelength_vacuum_angstrom, field, temperature
            ).wavelength_angstrom
            for line in BALMER_LINES
            if line.upper_level <= MAXIMUM_H2DB_BALMER_UPPER_LEVEL
            and line.upper_level in physics.transitions.transitions_by_upper_level
        ])
        centers = centers[(centers > 912.0) & (centers < 100_000.0)]
        extra.append(np.arange(max(912.0, centers.min() - 150.0), min(100_000.0, centers.max() + 150.0), 10.0))
        extra.extend(center + np.arange(-4.0, 4.001, 0.2) for center in centers)
    if extra:
        mesh = np.concatenate(extra)
        hooks["additional_structure_wavelength_angstrom"] = mesh[(mesh > 100.0) & (mesh < 100_000.0)]
    return hooks


def default_magnetic_da_wavelength_grid() -> FloatArray:
    """Return a 3600--7000 A grid resolving magnetic Balmer components."""

    broad = np.arange(3_600.0, 7_000.0001, 0.25)
    cores = [
        np.arange(
            line.wavelength_vacuum_angstrom - 35.0,
            line.wavelength_vacuum_angstrom + 35.0001,
            0.05,
        )
        for line in BALMER_LINES[:4]
    ]
    return np.unique(np.round(np.concatenate((broad, *cores)), 6))


__all__ = [
    "cyclotron_structure_wavelengths",
    "lyman_manifolds",
    "magnetic_structure_hooks",
    "BalmerLineTemplate",
    "DAH_WAVELENGTH_RANGE_ANGSTROM",
    "LINEAR_ZEEMAN_FREQUENCY_HZ_PER_GAUSS",
    "LinearZeemanTriplet",
    "MAXIMUM_H2DB_BALMER_UPPER_LEVEL",
    "MagneticPhysics",
    "PolarizedOpacity",
    "SurfaceCells",
    "WEAK_FIELD_MAXIMUM_MEGAGAUSS",
    "default_magnetic_da_wavelength_grid",
    "dipole_surface_cells",
    "frequency_hilbert_dispersion",
    "h2db_balmer_manifolds",
    "motional_stark_profile",
    "motional_stark_shift_hz",
    "h2db_intrashell_manifolds",
    "h2db_paschen_brackett_manifolds",
    "linear_zeeman_triplet",
    "magnetic_continuum",
    "rwa_dispersion",
    "synthesize_magnetic_hydrogen_spectrum",
    "uniform_field_surface_cells",
    "weak_field_balmer_manifolds",
]
