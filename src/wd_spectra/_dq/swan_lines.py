"""C2 Swan opacity from a line list, with thermal Doppler profiles.

Every Swan (d-a) line of the supplied list is evaluated with its thermal
Gaussian,

    sigma_nu = nu_0 sqrt(k T / (24 m_H)) / c,

at the exact layer temperature, with no collision broadening. The DQ model
uses the Hornkohl/Parigger lines completed with ExoMol 8states
(``swan-completed.npz``). The other C2 systems keep their tabulated opacity
(see :mod:`wd_spectra.c2_profiles`).

``SwanLineList`` evaluates the lines on arbitrary wavelengths. A query/line
CSR incidence map is built once per wavelength grid from a declared ceiling
temperature; each column uses its actual temperature and discards the
unnormalised Gaussian tail beyond eight sigma. The omitted two-sided
Gaussian area is only erfc(8/sqrt(2)) = 1.24e-15 per line. No temperature or
wavelength bucketing is used.

``CellAveragedSwanLines`` averages the lines over a depth cell in which the
Blouin & Dufour (2019) density shift varies linearly (analytic integral of
each Gaussian over the shift interval). This integrates extinction along a
ray; it is not wavelength smoothing, and line areas are not rescaled.

``CachedSwanLines`` keeps the exact-temperature line strengths and their
prefix sums in a byte-bounded LRU cache, without pruning, rounding,
interpolation or a change of summation order.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from wd_spectra.constants import BOLTZMANN, HYDROGEN_MASS


LIGHT_SPEED = 2.99792458e10
SECOND_RADIATION_CONSTANT_CM_K = 1.438776877
TRUNCATION_SIGMA = 8.0
GAUSSIAN_TAIL_AREA_BOUND = math.erfc(TRUNCATION_SIGMA / math.sqrt(2.0))


def _grid_fingerprint(wavelength: np.ndarray) -> str:
    values = np.ascontiguousarray(wavelength, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class _QueryLineMap:
    wavelength: np.ndarray
    wavenumber: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    fractional_offset: np.ndarray
    fingerprint: str


class SwanLineList:
    """Thermal-Gaussian Swan cross section of every line in a line list.

    Parameters
    ----------
    table
        The complete C2 cross-section table. Its molecular partition function
        is used directly, without a Swan-only partition convention.
    maximum_temperature
        Ceiling used only to preselect possible query/line overlaps. The
        default is the top of the supplied opacity-temperature grid.
    branches
        ``.npz`` file whose ``lines`` rows are wavenumber (cm^-1), A*g_upper
        and lower-state energy (cm^-1).
    """

    def __init__(
        self,
        table,
        maximum_temperature: float | None = None,
        *,
        branches: Path,
        cache_grids: int = 4,
        cache_map_bytes: int = 64 * 1024**2,
    ):
        if cache_grids < 1 or cache_map_bytes < 0:
            raise ValueError("invalid Swan line-list cache size")
        branches = Path(branches)
        with np.load(branches, allow_pickle=False) as archive:
            lines = np.asarray(archive["lines"][:3], dtype=float)
        if (
            lines.ndim != 2
            or lines.shape[0] != 3
            or lines.shape[1] == 0
            or np.any(~np.isfinite(lines))
            or np.any(lines[0] <= 0)
            or np.any(lines[1] < 0)
            or np.any(lines[2] < 0)
        ):
            raise ValueError("invalid raw Swan line cache")
        order = np.argsort(lines[0], kind="stable")
        self.nu = np.ascontiguousarray(lines[0, order])
        self.ag = np.ascontiguousarray(lines[1, order])
        self.lower_energy = np.ascontiguousarray(lines[2, order])
        for values in (self.nu, self.ag, self.lower_energy):
            values.setflags(write=False)

        maximum = (
            float(table.temperature_K[-1])
            if maximum_temperature is None
            else float(maximum_temperature)
        )
        if (
            not np.isfinite(maximum)
            or maximum <= 0
            or maximum < table.temperature_K[0]
            or maximum > table.temperature_K[-1]
            or maximum > table.partition_temperature_K[-1]
        ):
            raise ValueError("maximum temperature outside supplied C2 data")
        self.table = table
        self.maximum_temperature = maximum
        self.maximum_velocity_fraction = self._velocity_fraction(maximum)
        if TRUNCATION_SIGMA * self.maximum_velocity_fraction >= 1:
            raise ValueError("temperature ceiling invalidates overlap bounds")

        self.cache_grids = int(cache_grids)
        self.cache_map_bytes = int(cache_map_bytes)
        self._maps: OrderedDict[str, _QueryLineMap] = OrderedDict()

    @staticmethod
    def _velocity_fraction(temperature: float) -> float:
        return float(
            np.sqrt(BOLTZMANN * temperature / (24.0 * HYDROGEN_MASS))
            / LIGHT_SPEED
        )

    @staticmethod
    def _remember(cache: OrderedDict, key, value, limit: int):
        if limit == 0:
            return value
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)
        return value

    def _query_map(
        self, wavelength: np.ndarray, maximum_temperature: float | None = None
    ) -> _QueryLineMap:
        maximum = (
            self.maximum_temperature
            if maximum_temperature is None
            else float(maximum_temperature)
        )
        if (
            not np.isfinite(maximum)
            or maximum < self.table.temperature_K[0]
            or maximum > self.maximum_temperature
        ):
            raise ValueError("query-map temperature outside declared range")
        grid_fingerprint = _grid_fingerprint(wavelength)
        fingerprint = (
            grid_fingerprint
            if maximum == self.maximum_temperature
            else f"{grid_fingerprint}:{maximum.hex()}"
        )
        cached = self._maps.get(fingerprint)
        if cached is not None:
            # The cryptographic fingerprint is the cache key; the exact check
            # also makes accidental in-process misuse fail deterministically.
            if not np.array_equal(cached.wavelength, wavelength):
                raise RuntimeError("wavelength-grid fingerprint collision")
            self._maps.move_to_end(fingerprint)
            return cached

        query = 1e8 / wavelength
        extent = TRUNCATION_SIGMA * self._velocity_fraction(maximum)
        lower = np.searchsorted(self.nu, query / (1.0 + extent), side="left")
        upper = np.searchsorted(self.nu, query / (1.0 - extent), side="right")
        counts = upper - lower
        indptr = np.empty(len(query) + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        indices = np.empty(int(indptr[-1]), dtype=np.int32)
        cursor = 0
        for lo, hi in zip(lower, upper):
            count = int(hi - lo)
            if count:
                indices[cursor : cursor + count] = np.arange(lo, hi, dtype=np.int32)
                cursor += count
        repeated_query = np.repeat(query, counts)
        centers = self.nu[indices]
        fractional_offset = (repeated_query - centers) / centers
        saved_wave = np.array(wavelength, copy=True)
        saved_wave.setflags(write=False)
        for values in (query, indptr, indices, fractional_offset):
            values.setflags(write=False)
        result = _QueryLineMap(
            wavelength=saved_wave,
            wavenumber=query,
            indptr=indptr,
            indices=indices,
            fractional_offset=fractional_offset,
            fingerprint=fingerprint,
        )
        self._remember(self._maps, fingerprint, result, self.cache_grids)
        # Shifted query grids can contain very different numbers of line
        # overlaps. A count-only cache is not a bound on memory. Eviction
        # changes reuse only; the exact newly computed map is still returned.
        def map_bytes(value):
            return sum(x.nbytes for x in (
                value.wavelength,value.wavenumber,value.indptr,
                value.indices,value.fractional_offset))
        retained_bytes=sum(map_bytes(value) for value in self._maps.values())
        while retained_bytes>self.cache_map_bytes:
            _,removed=self._maps.popitem(last=False)
            retained_bytes-=map_bytes(removed)
        return result

    def _line_strength(self, temperature: float) -> np.ndarray:
        partition = float(self.table.molecular_partition_function(temperature))
        strength = (
            self.ag
            * np.exp(
                -SECOND_RADIATION_CONSTANT_CM_K * self.lower_energy / temperature
            )
            * -np.expm1(-SECOND_RADIATION_CONSTANT_CM_K * self.nu / temperature)
            / (8.0 * np.pi * LIGHT_SPEED * self.nu**2 * partition)
        )
        if np.any(~np.isfinite(strength)) or np.any(strength < 0):
            raise FloatingPointError("invalid raw Swan integrated strength")
        return strength

    def _swan_column_from_map(self, mapping: _QueryLineMap, temperature: float) -> np.ndarray:
        velocity = self._velocity_fraction(temperature)
        offset = mapping.fractional_offset
        inside = np.abs(offset) <= TRUNCATION_SIGMA * velocity
        data = np.zeros_like(offset)
        selected = mapping.indices[inside]
        data[inside] = (
            np.exp(-0.5 * (offset[inside] / velocity) ** 2)
            / (np.sqrt(2.0 * np.pi) * self.nu[selected] * velocity)
        )
        operator = csr_matrix(
            (data, mapping.indices, mapping.indptr),
            shape=(len(mapping.wavelength), len(self.nu)),
            copy=False,
        )
        result = np.asarray(operator @ self._line_strength(temperature)).ravel()
        if np.any(~np.isfinite(result)) or np.any(result < 0):
            raise FloatingPointError("invalid Swan line-list cross section")
        return result

    def swan_column(self, wavelength, temperature: float) -> np.ndarray:
        """Swan cross section on ``wavelength`` at one exact temperature."""
        w = np.asarray(wavelength, dtype=float)
        t = float(temperature)
        if w.ndim != 1 or np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("wavelength must be finite, positive and one-dimensional")
        if (
            not np.isfinite(t)
            or t < self.table.temperature_K[0]
            or t > self.maximum_temperature
            or t < self.table.partition_temperature_K[0]
        ):
            raise ValueError("temperature outside declared Swan line-list range")
        return self._swan_column_from_map(
            self._query_map(w, maximum_temperature=t), t
        )


class CellAveragedSwanLines(SwanLineList):
    """Swan lines averaged over a cell with a linearly varying density shift.

    Within a cell the line strengths and widths are constant and the shift
    varies linearly with column mass between ``shift_left`` and
    ``shift_right``. Temperature and abundance variation still require
    ordinary cell refinement.
    """

    def cumulative(self, query_wavenumber, temperature):
        q=np.asarray(query_wavenumber,dtype=float)
        if q.ndim!=1 or np.any(~np.isfinite(q)):
            raise ValueError('Finite 1D wavenumbers required')
        # Negative wavenumbers have exactly zero support in this bounded list.
        positive=q>0
        out=np.zeros_like(q)
        if not np.any(positive):
            return out
        mapping=self._query_map(
            1e8/q[positive], maximum_temperature=temperature
        )
        velocity=self._velocity_fraction(temperature)
        strength=self._line_strength(temperature)
        prefix=np.r_[0.,np.cumsum(strength)]
        index=np.searchsorted(self.nu,q[positive],side='left')
        offset=mapping.fractional_offset
        # Correct a cheap zero-width prefix integral only near each boundary.
        # Beyond eight sigma the omitted Gaussian area is <1.3e-15 per line.
        inside=np.abs(offset)<=TRUNCATION_SIGMA*velocity
        corrections=np.zeros_like(offset)
        corrections[inside]=ndtr(offset[inside]/velocity)-(offset[inside]>0)
        operator=csr_matrix((corrections,mapping.indices,mapping.indptr),
            shape=(len(mapping.wavelength),len(self.nu)),copy=False)
        out[positive]=prefix[index]+operator@strength
        return out

    def cell_average(self, wavelength, temperature, shift_left, shift_right):
        w=np.asarray(wavelength,dtype=float)
        if (w.ndim!=1 or np.any(~np.isfinite(w)) or np.any(w<=0)
            or not np.isfinite(temperature) or temperature<self.table.temperature_K[0]
            or temperature>self.maximum_temperature
            or not np.isfinite(shift_left) or not np.isfinite(shift_right)):
            raise ValueError('Invalid spatial line quadrature state')
        low,high=sorted((float(shift_left),float(shift_right)))
        span=high-low
        q=1e8/w
        if span==0:
            shifted=q-low
            result=np.zeros_like(w);use=shifted>0
            result[use]=self.swan_column(1e8/shifted[use],temperature)
            return result
        # Tiny spatial shifts use direct Gaussian quadrature to avoid
        # cancellation of two almost equal prefix integrals. GL8 resolves
        # this branch (span < 0.01 of the narrowest list Doppler sigma).
        if span<.01*self.nu[0]*self._velocity_fraction(temperature):
            x,weights=np.polynomial.legendre.leggauss(8)
            result=np.zeros_like(w)
            for xj,wj in zip(x,weights):
                shifted=q-(low+.5*(xj+1)*span);use=shifted>0
                result[use]+=.5*wj*self.swan_column(1e8/shifted[use],temperature)
            return result
        result=(self.cumulative(q-low,temperature)-self.cumulative(q-high,temperature))/span
        # The CDF difference is nonnegative; roundoff is bounded by prefix
        # summation, not a profile/area renormalization.
        tolerance=2e-13*np.sum(self._line_strength(temperature))/span
        if np.min(result)<-tolerance:
            raise FloatingPointError('Negative spatially integrated opacity')
        return np.maximum(result,0.)


class CachedSwanLines(CellAveragedSwanLines):
    """CellAveragedSwanLines with a byte-bounded exact-temperature strength cache.

    Each cache belongs to one line-list evaluator, never to global state.
    """

    def __init__(self, *args, strength_cache_bytes=1024**3, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(strength_cache_bytes) or strength_cache_bytes < 0:
            raise ValueError('Finite nonnegative cache budget required')
        self.strength_cache_bytes = int(strength_cache_bytes)
        self._thermal_cache = OrderedDict()
        self._thermal_bytes = 0
        self.thermal_hits = self.thermal_misses = 0

    def set_strength_cache_bytes(self, budget):
        """Change storage policy only; release entries before new allocations."""
        if not np.isfinite(budget) or budget < 0:
            raise ValueError('Finite nonnegative cache budget required')
        self.strength_cache_bytes = int(budget)
        while self._thermal_cache and self._thermal_bytes > self.strength_cache_bytes:
            _, old = self._thermal_cache.popitem(last=False)
            self._thermal_bytes -= sum(a.nbytes for a in old)

    def _thermal(self, temperature):
        key = float(temperature)
        if key in self._thermal_cache:
            self._thermal_cache.move_to_end(key)
            self.thermal_hits += 1
            return self._thermal_cache[key]
        self.thermal_misses += 1
        strength = super()._line_strength(temperature)
        prefix = np.r_[0., np.cumsum(strength)]
        strength.setflags(write=False)
        prefix.setflags(write=False)
        size = strength.nbytes + prefix.nbytes
        while self._thermal_cache and self._thermal_bytes + size > self.strength_cache_bytes:
            _, old = self._thermal_cache.popitem(last=False)
            self._thermal_bytes -= sum(a.nbytes for a in old)
        if size <= self.strength_cache_bytes:
            self._thermal_cache[key] = (strength, prefix)
            self._thermal_bytes += size
        return strength, prefix

    def _line_strength(self, temperature):
        return self._thermal(temperature)[0]

    def cumulative(self, query_wavenumber, temperature):
        q = np.asarray(query_wavenumber, dtype=float)
        if q.ndim != 1 or np.any(~np.isfinite(q)):
            raise ValueError('Finite 1D wavenumbers required')
        positive = q > 0
        out = np.zeros_like(q)
        if not np.any(positive):
            return out
        mapping = self._query_map(1e8/q[positive], maximum_temperature=temperature)
        velocity = self._velocity_fraction(temperature)
        strength, prefix = self._thermal(temperature)
        index = np.searchsorted(self.nu, q[positive], side='left')
        offset = mapping.fractional_offset
        inside = np.abs(offset) <= TRUNCATION_SIGMA*velocity
        corrections = np.zeros_like(offset)
        corrections[inside] = ndtr(offset[inside]/velocity) - (offset[inside] > 0)
        operator = csr_matrix((corrections, mapping.indices, mapping.indptr),
            shape=(len(mapping.wavelength), len(self.nu)), copy=False)
        out[positive] = prefix[index] + operator @ strength
        return out
