"""Magnetic hydrogen-atmosphere (DAH) models on the shared structure solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from types import MappingProxyType
from typing import Callable, Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike

from ..atmosphere import Atmosphere
from ..magnetic import (
    DAH_WAVELENGTH_RANGE_ANGSTROM,
    WEAK_FIELD_MAXIMUM_MEGAGAUSS,
    balmer_component_drift_rate,
    drift_resolved_field_edges,
    field_binned_surface_cells,
    MagneticPhysics,
    SurfaceCells,
    _paschen_brackett_lookup_field,
    _validate_surface_cells,
    default_magnetic_da_wavelength_grid,
    dipole_surface_cells,
    magnetic_structure_hooks,
    synthesize_magnetic_hydrogen_spectrum,
    uniform_field_surface_cells,
)
from ..magnetic_atomic import (
    H2dbTransitionDatabase,
    read_h2db_energy_database,
    read_h2db_paschen_brackett_transitions,
    read_h2db_transition_database,
    read_motional_stark_table,
)
from .common import (
    ModelData,
    ModelResult,
    Quality,
    atmosphere_with_model_request_fingerprint,
    fixed_synthesis_atmosphere,
    model_request_fingerprint,
    numerical_resolution,
    warn_if_atmosphere_not_converged,
)
from .stellar import (
    DAConfig,
    _da_self_broadening_prescription,
    compute_da,
)


# Tremblay et al. (2015) find that 1--50 kG already inhibits photospheric
# convection; Gentile Fusillo et al. (2018) need a radiative atmosphere for a
# ~43 kG DAH.
CONVECTION_SUPPRESSION_FIELD_MEGAGAUSS = 0.05


@dataclass(frozen=True)
class DAHConfig:
    """Magnetic pure-hydrogen white dwarf.

    ``field_geometry="uniform"`` gives every surface element the field
    ``magnetic_field_megagauss`` with an unknown (isotropic) direction, or
    the fixed ``field_angle_deg`` to the line of sight.  ``"dipole"`` is an
    offset dipole with inclination ``dipole_inclination_deg`` between its
    axis and the line of sight and displacement ``dipole_offset_radius`` =
    (ax, ay, az) in stellar radii in the magnetic-axis frame; the field is
    the polar field of the undisplaced dipole (``dipole-polar``, as tabulated
    by Hardy et al. 2023) or the visible projected-area mean modulus.

    Defaults: a nonmagnetic DA structure, normalized Kurucz/Griem Balmer
    profiles, scalar magnetic transfer and, above 1 MG, stationary-state RWA
    photoionization (Rohrmann 2026) with the magnetic Saha/HM EOS and
    centered-motion populations evaluated on that structure in each surface
    cell. :func:`paper_dah_config` returns the 2026 paper prescription, which
    keeps the zero-field EOS and bound-free opacity. The equilibrium
    certificate applies to the nonmagnetic structure, not to an independently
    relaxed surface map.

    ``mixing_length_alpha=None`` selects the automatic policy: ML2/alpha=0.7
    below 0.05 MG and a radiative atmosphere at stronger fields.
    ``return_stokes=True`` requires full transfer and uncompressed dipoles;
    it returns optical-convention IQUV in a common observer sky basis.
    Opt-in cyclotron synthesis requires uncompressed dipoles even for Stokes I.
    """

    effective_temperature: float = 16_700.0
    logg: float = 8.07
    magnetic_field_megagauss: float = 0.325
    quality: Quality = "standard"
    field_geometry: Literal["uniform", "dipole"] = "uniform"
    field_angle_deg: float | None = None
    field_strength_definition: Literal["dipole-polar", "visible-mean"] = "dipole-polar"
    dipole_inclination_deg: float = 60.0
    dipole_offset_radius: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disk_field_bins: int | None = 21
    polarized_transfer: Literal["full-stokes-iquv", "scalar-stokes-i"] = (
        "scalar-stokes-i"
    )
    include_rwa_photoionization: bool = True
    include_magnetic_eos: bool = True
    include_centered_motion: bool = True
    mixing_length_alpha: float | None = None
    # Opt-in; takes precedence over disk_field_bins.
    disk_component_drift_angstrom: float | None = None
    # Polarimetric output uses signed, uncompressed surface geometry.
    return_stokes: bool = False
    sky_position_angle_deg: float = 0.0
    # Finite proton mass in the H2db Balmer component positions (opt-in).
    include_finite_nuclear_mass: bool = False
    # The n=2 -> 2 components (2s0 -> 2p+1, 2p-1 -> 2s0, 2p0 -> 2s0; opt-in).
    include_intrashell_lines: bool = False
    balmer_line_broadening: Literal["zero_field_stark", "motional"] = "zero_field_stark"
    motional_scale: float = 1.0
    # The n=3, 4 H2db components of the Paschen and Brackett lines (opt-in).
    include_paschen_brackett_lines: bool = False
    # Magneto-ionic free electrons with the cyclotron resonance, in the synthesis only (opt-in;
    # restored from 4e73b43 without its mean-field structure).
    include_cyclotron_absorption: bool = False
    # The polarization absorbed by electrons moving along the field, in the cyclotron resonance (opt-in).
    include_cyclotron_electron_motion: bool = False
    # The Lyman components 1s0 -> n=2..4, in the synthesis and in a relaxed structure (opt-in).
    include_lyman_lines: bool = False
    # Opt-in: relax the structure with the magnetic opacities and EOS of a
    # uniform field of this strength and unknown direction (isotropic angle
    # average; magnetic.magnetic_structure_hooks). None = zero-field structure.
    relaxed_structure_field_megagauss: float | None = None


def _validate_transfer_config(config: DAHConfig, *, custom_surface_cells: bool = False) -> None:
    if config.include_cyclotron_electron_motion and not config.include_cyclotron_absorption:
        raise ValueError("include_cyclotron_electron_motion requires include_cyclotron_absorption=True")
    if not np.isfinite(config.sky_position_angle_deg):
        raise ValueError("sky_position_angle_deg must be finite")
    if config.sky_position_angle_deg != 0.0 and not config.return_stokes:
        raise ValueError("sky_position_angle_deg requires return_stokes=True")
    if config.return_stokes:
        if config.polarized_transfer != "full-stokes-iquv":
            raise ValueError("return_stokes requires polarized_transfer='full-stokes-iquv'")
        if config.disk_component_drift_angstrom is not None and not custom_surface_cells:
            raise ValueError("return_stokes does not support disk_component_drift_angstrom compression")
        if (not custom_surface_cells and config.field_geometry == "dipole"
                and config.disk_field_bins is not None):
            raise ValueError("return_stokes requires disk_field_bins=None for a dipole")
    if (
        config.include_cyclotron_absorption
        and not custom_surface_cells
        and config.field_geometry == "dipole"
        and (config.disk_field_bins is not None or config.disk_component_drift_angstrom is not None)
    ):
        raise ValueError(
            "include_cyclotron_absorption requires disk_field_bins=None and "
            "disk_component_drift_angstrom=None for a dipole"
        )


# The 2026 paper comparison (Section ``sec:dah``): zero-field EOS and bound-free
# opacity on the nonmagnetic structure, i.e. the public default until 2026-10-25.
# These physics switches are fixed; the transfer mode is not part of them.
DAH_PAPER_PRESCRIPTION: Mapping[str, object] = MappingProxyType({
    "include_rwa_photoionization": False,
    "include_magnetic_eos": False,
    "include_centered_motion": False,
    "include_finite_nuclear_mass": False,
    "include_intrashell_lines": False,
    "include_paschen_brackett_lines": False,
    "include_cyclotron_absorption": False,
    "include_cyclotron_electron_motion": False,
    "include_lyman_lines": False,
})


def paper_dah_config(**parameters: object) -> DAHConfig:
    """Return a :class:`DAHConfig` with the 2026 paper prescription.

    ``parameters`` set the stellar, geometry, transfer and numerical inputs;
    they may not override the physics in :data:`DAH_PAPER_PRESCRIPTION`.
    Transfer defaults to scalar Stokes I, as in the paper figure;
    ``polarized_transfer="full-stokes-iquv"`` keeps the same physics.
    """

    fixed = sorted(set(parameters) & set(DAH_PAPER_PRESCRIPTION))
    if fixed:
        raise ValueError(f"paper_dah_config fixes {', '.join(fixed)}; use DAHConfig instead")
    return DAHConfig(**{  # type: ignore[arg-type]
        "polarized_transfer": "scalar-stokes-i", **DAH_PAPER_PRESCRIPTION, **parameters,
    })


def dah_surface_cells(
    config: DAHConfig,
    *,
    transitions: H2dbTransitionDatabase | None = None,
    wavelength_range_angstrom: tuple[float, float] = DAH_WAVELENGTH_RANGE_ANGSTROM,
) -> SurfaceCells:
    """Return the visible-disk quadrature of a configuration.

    With ``disk_component_drift_angstrom`` a dense offset-dipole grid is
    compressed using a sampled estimate of Balmer-component wavelength drift
    in ``wavelength_range_angstrom``. This is not a flux-error tolerance.
    Above 1 MG the H2db ``transitions`` (by default the bundled subset)
    supply the drift. Without a table, or below its floor, the normal-triplet
    estimate is used, matching the selected synthesis data.
    """

    _validate_transfer_config(config)
    drift = config.disk_component_drift_angstrom
    if drift is not None and (not np.isfinite(drift) or drift <= 0.0):
        raise ValueError("disk_component_drift_angstrom must be finite and positive")
    if config.field_geometry == "uniform":
        if config.dipole_offset_radius != (0.0, 0.0, 0.0):
            raise ValueError("dipole_offset_radius applies to field_geometry='dipole'")
        if config.disk_component_drift_angstrom is not None:
            raise ValueError("disk_component_drift_angstrom applies to field_geometry='dipole'")
        return uniform_field_surface_cells(
            config.magnetic_field_megagauss, field_angle_deg=config.field_angle_deg,
            signed_geometry=config.return_stokes,
            sky_position_angle_deg=config.sky_position_angle_deg,
        )
    if config.field_geometry == "dipole":
        if config.field_angle_deg is not None:
            raise ValueError("field_angle_deg applies to field_geometry='uniform'")
        if config.disk_component_drift_angstrom is not None:
            return _drift_resolved_dipole_cells(config, transitions, wavelength_range_angstrom)
        return dipole_surface_cells(
            config.magnetic_field_megagauss,
            field_strength_definition=config.field_strength_definition,
            inclination_deg=config.dipole_inclination_deg,
            offset_vector_radius=tuple(config.dipole_offset_radius),  # type: ignore[arg-type]
            n_field_bins=config.disk_field_bins,
            signed_geometry=config.return_stokes,
            sky_position_angle_deg=config.sky_position_angle_deg,
        )
    raise ValueError("field_geometry must be 'uniform' or 'dipole'")


# Dense raw quadrature for the drift-resolved disk. Distinct field bins
# require new opacity/source calculations; limb rays share those results.
DRIFT_RESOLVED_RAW_MU_NODES = 192
DRIFT_RESOLVED_RAW_AZIMUTHS = 384
DRIFT_RESOLVED_LIMB_BINS = 8


def _drift_resolved_dipole_cells(
    config: DAHConfig,
    transitions: H2dbTransitionDatabase | None,
    wavelength_range_angstrom: tuple[float, float],
) -> SurfaceCells:
    offset = np.asarray(config.dipole_offset_radius, dtype=np.float64)
    if offset.shape != (3,) or np.any(~np.isfinite(offset)) or np.linalg.norm(offset) >= 0.8:
        raise ValueError("dipole_offset_radius must be three finite values with modulus < 0.8")
    distance_scale = 1.0 - float(np.linalg.norm(offset))
    raw = dipole_surface_cells(
        config.magnetic_field_megagauss,
        field_strength_definition=config.field_strength_definition,
        inclination_deg=config.dipole_inclination_deg,
        offset_vector_radius=tuple(config.dipole_offset_radius),  # type: ignore[arg-type]
        n_mu=int(np.ceil(DRIFT_RESOLVED_RAW_MU_NODES / distance_scale)),
        n_azimuth=int(np.ceil(DRIFT_RESOLVED_RAW_AZIMUTHS / distance_scale)),
        n_field_bins=None,
    )
    if transitions is None and raw.maximum_field_megagauss > WEAK_FIELD_MAXIMUM_MEGAGAUSS:
        data = ModelData.default()
        data.require(data.h2db_balmer_subset)
        transitions = read_h2db_transition_database(data.h2db_balmer_subset)
    paschen_brackett = None
    if transitions is not None and config.include_paschen_brackett_lines:
        data = ModelData.default()
        data.require(data.h2db_paschen_brackett_subset)
        paschen_brackett = read_h2db_paschen_brackett_transitions(data.h2db_paschen_brackett_subset)
    sampled = (
        float(np.min(raw.field_strength_megagauss)),
        float(np.max(raw.field_strength_megagauss)),
    )
    if sampled[0] == sampled[1]:
        edges = [sampled[0], np.nextafter(sampled[1], np.inf)]
        return field_binned_surface_cells(raw, edges, n_limb_bins=DRIFT_RESOLVED_LIMB_BINS)
    edges = drift_resolved_field_edges(
        sampled,
        lambda grid: balmer_component_drift_rate(
            grid, wavelength_range_angstrom, transitions,
            finite_nuclear_mass=config.include_finite_nuclear_mass,
            intrashell_lines=config.include_intrashell_lines,
            paschen_brackett_transitions=paschen_brackett,
        ),
        float(config.disk_component_drift_angstrom),  # type: ignore[arg-type]
    )
    return field_binned_surface_cells(raw, edges, n_limb_bins=DRIFT_RESOLVED_LIMB_BINS)


# Zhao & Stancil (2007) quantum cross sections agree with the RWA to <~0.3 dex
# through 211 MG and differ by up to 1-2 dex per transition at 235 MG
# (docs/development/history/dah-rwa-default-2026-10-25.md).
RWA_VALIDATED_FIELD_MEGAGAUSS = 200.0


# Above this, adjacent equal-weight bins can place H2db components tens of
# Angstroms apart (docs/development/history/dah-disk-quadrature-2026-10-08.md).
EQUAL_WEIGHT_BIN_COMB_FIELD_MEGAGAUSS = 100.0


def _domain_notes(config: DAHConfig, cells: SurfaceCells, strong: bool,
                  *, custom_surface_cells: bool = False) -> list[str]:
    """Documented approximations that apply to this particular request."""

    maximum = cells.maximum_field_megagauss
    notes = []
    if strong and config.include_rwa_photoionization and maximum > RWA_VALIDATED_FIELD_MEGAGAUSS:
        notes.append(
            "RWA bound-free opacity beyond its tested range: per-transition cross "
            "sections differ from quantum calculations by up to 1-2 dex at 235 MG "
            f"(validated to ~0.3 dex below {RWA_VALIDATED_FIELD_MEGAGAUSS:g} MG)"
        )
    if strong and not config.include_rwa_photoionization:
        notes.append(
            "zero-field H I bound-free and dissolved-level Balmer pseudo-continuum "
            "retained above 1 MG"
        )
    if config.disk_component_drift_angstrom is not None:
        notes.append(
            "component drift is a screened, sampled binning estimate, not a "
            "flux-error bound or validation of magnetic continuum/structure physics"
        )
    if (
        not custom_surface_cells
        and config.field_geometry == "dipole"
        and config.disk_component_drift_angstrom is None
        and config.disk_field_bins is not None
        and maximum > EQUAL_WEIGHT_BIN_COMB_FIELD_MEGAGAUSS
    ):
        notes.append(
            "equal-weight field bins can under-resolve the field spread above "
            f"{EQUAL_WEIGHT_BIN_COMB_FIELD_MEGAGAUSS:g} MG; see "
            "disk_component_drift_angstrom"
        )
    return notes


def structure_field_megagauss(cells: SurfaceCells) -> float:
    """Projected-area mean field modulus of a visible-disk quadrature."""

    return float(np.sum(cells.projected_weight * cells.field_strength_megagauss))


def _validate(config: DAHConfig, *, custom_surface_cells: bool = False) -> None:
    if not isinstance(config, DAHConfig):
        raise TypeError("compute_dah requires a DAHConfig")
    _validate_transfer_config(config, custom_surface_cells=custom_surface_cells)
    if not np.isfinite(config.effective_temperature) or not (
        5_000.0 <= config.effective_temperature <= 40_000.0
    ):
        raise ValueError("DAH effective_temperature must lie in 5000--40000 K")
    if not np.isfinite(config.logg) or not 7.0 <= config.logg <= 9.5:
        raise ValueError("DAH logg must lie in 7.0--9.5")
    field = float(config.magnetic_field_megagauss)
    if not np.isfinite(field) or field < 0.0:
        raise ValueError("magnetic_field_megagauss must be finite and nonnegative")
    if config.polarized_transfer not in ("full-stokes-iquv", "scalar-stokes-i"):
        raise ValueError("polarized_transfer must be 'full-stokes-iquv' or 'scalar-stokes-i'")
    if config.balmer_line_broadening not in ("zero_field_stark", "motional"):
        raise ValueError("balmer_line_broadening must be 'zero_field_stark' or 'motional'")
    if not (np.isfinite(config.motional_scale) and config.motional_scale >= 0.0):
        raise ValueError("motional_scale must be finite and non-negative")
    relaxed = config.relaxed_structure_field_megagauss
    if relaxed is not None and (not np.isfinite(relaxed) or relaxed <= 0.0):
        raise ValueError("relaxed_structure_field_megagauss must be finite and positive")
    drift = config.disk_component_drift_angstrom
    if custom_surface_cells and drift is not None:
        raise ValueError("custom surface_cells do not support disk_component_drift_angstrom compression")
    if drift is not None and (not np.isfinite(drift) or drift <= 0.0):
        raise ValueError("disk_component_drift_angstrom must be finite and positive")
    if drift is not None and config.field_geometry != "dipole":
        raise ValueError("disk_component_drift_angstrom applies to field_geometry='dipole'")


def _snapshot_surface_cells(cells: SurfaceCells, config: DAHConfig) -> SurfaceCells:
    """Own immutable numeric inputs so callbacks cannot change a recorded map."""

    if not isinstance(cells, SurfaceCells):
        raise TypeError("surface_cells must be a SurfaceCells instance")
    arrays = {}
    for name in ("field_strength_megagauss", "field_ray_cosine", "ray_mu",
                 "projected_weight", "field_azimuth_rad"):
        value = getattr(cells, name)
        if name == "field_azimuth_rad" and value is None:
            arrays[name] = None
            continue
        if np.iscomplexobj(value):
            raise ValueError("surface cell arrays must be real")
        try:
            array = np.array(value, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError("surface cell arrays must be real numeric arrays") from error
        if name == "field_azimuth_rad":
            array += np.deg2rad(config.sky_position_angle_deg % 360.)
        array.setflags(write=False)
        arrays[name] = array
    bounds = cells.field_bounds_megagauss
    if bounds is not None:
        if np.iscomplexobj(bounds):
            raise ValueError("field bounds must be real")
        try:
            array = np.asarray(bounds, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("field bounds must be two real numbers") from error
        if array.shape != (2,):
            raise ValueError("field bounds must be two real numbers")
        bounds = tuple(float(x) for x in array)
    snapshot = replace(cells, **arrays, field_bounds_megagauss=bounds,
                       field_bounds_exact=bool(cells.field_bounds_exact))
    _validate_surface_cells(snapshot, require_azimuth=config.return_stokes)
    return snapshot


def _surface_cells_sha256(cells: SurfaceCells, *, structure_only: bool = False) -> str:
    """Separate the shared structure inputs from the complete transfer map."""

    descriptor = dict(schema="dah-custom-structure-v1" if structure_only else "dah-custom-map-v1",
        cells=int(cells.projected_weight.size), bounds=cells.field_bounds_megagauss,
        bounds_exact=cells.field_bounds_exact)
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, allow_nan=False).encode())
    names = ["field_strength_megagauss", "projected_weight"]
    if not structure_only:
        names += ["field_ray_cosine", "ray_mu", "field_azimuth_rad"]
    for name in names:
        digest.update(name.encode("ascii") + b"\0")
        value = getattr(cells, name)
        digest.update(b"none" if value is None else np.asarray(value, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def _structure_request_config(config: DAHConfig, *, custom_surface_cells: bool) -> DAHConfig:
    # Line positions, the n=2 -> 2 lines and the Balmer kernel enter the synthesis only, so one relaxed
    # structure serves every setting of these options.
    options = dict(polarized_transfer="scalar-stokes-i", return_stokes=False, sky_position_angle_deg=0.,
                   include_finite_nuclear_mass=False, include_intrashell_lines=False,
                   balmer_line_broadening="zero_field_stark", motional_scale=1.0,
                   include_paschen_brackett_lines=False,
                   include_cyclotron_absorption=(config.include_cyclotron_absorption
                                                 and config.relaxed_structure_field_megagauss is not None),
                   include_cyclotron_electron_motion=False,
                   include_lyman_lines=(config.include_lyman_lines
                                        and config.relaxed_structure_field_megagauss is not None))
    if custom_surface_cells:
        # A supplied map replaces the built-in geometry controls. The actual
        # field distribution/weights/bounds are identified separately below.
        defaults = DAHConfig()
        for name in ("magnetic_field_megagauss", "field_geometry", "field_angle_deg",
                     "field_strength_definition", "dipole_inclination_deg", "dipole_offset_radius",
                     "disk_field_bins", "disk_component_drift_angstrom"):
            options[name] = getattr(defaults, name)
    return replace(config, **options)


def compute_dah(
    config: DAHConfig = DAHConfig(),
    wavelength: ArrayLike | None = None,
    *,
    data: ModelData | None = None,
    initial_atmosphere: Atmosphere | None = None,
    relax_atmosphere: bool = True,
    iteration_callback: Callable[[int, Atmosphere, Mapping[str, object]], None]
    | None = None,
    progress: Callable[[int, int], None] | None = None,
    surface_cells: SurfaceCells | None = None,
) -> ModelResult:
    """Compute a DA structure and its disk-integrated magnetic optical spectrum.

    By default the structure is nonmagnetic, with convection suppressed above
    0.05 MG, and the magnetic line calculation uses normalized Kurucz/Griem
    kernels. Above 1 MG, H2db component strengths are normalized at each depth
    including stimulated emission, before angular weighting. No observed
    spectrum, velocity, continuum correction or fitted scale enters synthesis.

    ``surface_cells`` supplies a custom visible-disk quadrature in place of
    the built-in geometry controls. Its actual fields, projected weights and
    bounds determine the shared structure; its ray directions and azimuths
    determine the spectrum. ``sky_position_angle_deg`` additionally rotates
    its supplied sky azimuths. Polarized output requires those azimuths.
    Drift compression is unsupported for custom maps.
    """

    custom_geometry = surface_cells is not None
    _validate(config, custom_surface_cells=custom_geometry)
    custom_cells = _snapshot_surface_cells(surface_cells, config) if surface_cells is not None else None
    data = ModelData.default() if data is None else data
    # The structure never depends on the transfer mode, returned Stokes
    # columns or observer sky axis. Retain the actual opacity/EOS choices
    # while sharing one structure claim.
    identity_options = {} if custom_cells is None else {
        "physical_data_identity": {
            "dah_custom_structure_sha256": _surface_cells_sha256(custom_cells, structure_only=True)
        }
    }
    request_fingerprint = model_request_fingerprint("DAH",
        _structure_request_config(config, custom_surface_cells=custom_geometry), data, **identity_options)
    resolution = numerical_resolution(config.quality)
    wave = (
        default_magnetic_da_wavelength_grid()
        if wavelength is None
        else np.asarray(wavelength, dtype=np.float64)
    )
    lower, upper = DAH_WAVELENGTH_RANGE_ANGSTROM
    if (
        wave.ndim != 1
        or wave.size < 2
        or np.any(~np.isfinite(wave))
        or np.any(np.diff(wave) <= 0.0)
        or wave[0] < lower
        or wave[-1] > upper
    ):
        raise ValueError(
            f"DAH synthesis requires a finite, increasing 1D wavelength grid "
            f"with at least two points in {lower:g}--{upper:g} A"
        )
    # The continuous field bounds (and so the atomic regime) do not depend on
    # the compression; a drift-resolved disk is built once the data are read.
    cells = (custom_cells if custom_cells is not None
             else dah_surface_cells(replace(config, disk_component_drift_angstrom=None)))
    maximum_field = cells.maximum_field_megagauss
    strong = maximum_field > WEAK_FIELD_MAXIMUM_MEGAGAUSS
    structure_field = structure_field_megagauss(cells)
    mixing_length_alpha = (
        (None if structure_field >= CONVECTION_SUPPRESSION_FIELD_MEGAGAUSS else 0.7)
        if config.mixing_length_alpha is None
        else config.mixing_length_alpha
    )
    self_broadening = _da_self_broadening_prescription(config.effective_temperature, None)
    transitions = energies = None
    if strong:
        data.require(data.h2db_balmer_subset)
        transitions = read_h2db_transition_database(data.h2db_balmer_subset)
        energies = read_h2db_energy_database(data.h2db_balmer_subset)
    paschen_brackett = None
    if strong and config.include_paschen_brackett_lines:
        data.require(data.h2db_paschen_brackett_subset)
        paschen_brackett = read_h2db_paschen_brackett_transitions(data.h2db_paschen_brackett_subset)
        lookup_bound = maximum_field if cells.field_bounds_exact else float(np.max(cells.field_strength_megagauss))
        _paschen_brackett_lookup_field(lookup_bound, paschen_brackett, config.include_finite_nuclear_mass)
    lyman = None
    if config.include_lyman_lines:
        relaxed = config.relaxed_structure_field_megagauss
        if not strong or (relaxed is not None and relaxed <= WEAK_FIELD_MAXIMUM_MEGAGAUSS):
            raise ValueError("include_lyman_lines requires fields above 1 MG (H2db components)")
        data.require(data.lyman_components)
        lyman = read_h2db_paschen_brackett_transitions(data.lyman_components)
    motional = None
    if strong and config.balmer_line_broadening == "motional":
        data.require(data.motional_stark_table)
        motional = read_motional_stark_table(data.motional_stark_table)
    if (not custom_geometry and config.disk_component_drift_angstrom is not None
            and config.field_geometry == "dipole"):
        # Components just outside the output window still contribute wings.
        cells = dah_surface_cells(
            config,
            transitions=transitions,
            wavelength_range_angstrom=(max(0.0, wave[0] - 100.0), wave[-1] + 100.0),
        )
        structure_field = structure_field_megagauss(cells)
    # In the normal-triplet regime the structure is the DA structure, whose
    # molecular chemistry (below 12000 K) the synthesis must also see.
    molecules = (not strong) and config.effective_temperature <= 12_000.0
    cia = None
    if molecules:
        from ..molecules import read_borysow_h2_h2_cia_table

        data.require(data.h2_h2_cia)
        cia = read_borysow_h2_h2_cia_table(data.h2_h2_cia)
    physics = MagneticPhysics(
        transitions,
        energies,
        include_molecular_absorption=molecules,
        h2_h2_cia_table=cia,
        include_rwa_photoionization=config.include_rwa_photoionization,
        include_magnetic_eos=config.include_magnetic_eos,
        include_centered_motion=config.include_centered_motion,
        include_finite_nuclear_mass=config.include_finite_nuclear_mass,
        motional_stark_table=motional,
        motional_scale=config.motional_scale,
        include_intrashell_lines=config.include_intrashell_lines,
        paschen_brackett_transitions=paschen_brackett,
        lyman_transitions=lyman,
        include_cyclotron_absorption=config.include_cyclotron_absorption,
        include_cyclotron_electron_motion=config.include_cyclotron_electron_motion,
        line_regime="h2db" if strong else "linear-zeeman",
    )
    if not relax_atmosphere and initial_atmosphere is None:
        raise ValueError("relax_atmosphere=False requires initial_atmosphere")

    structure_description: str
    if not relax_atmosphere:
        atmosphere = fixed_synthesis_atmosphere(initial_atmosphere, request_fingerprint)  # type: ignore[arg-type]
        structure_description = "caller-supplied structure (not re-relaxed)"
    else:
        relaxed_field = config.relaxed_structure_field_megagauss
        structure_hooks = None
        if relaxed_field is not None:
            relaxed_strong = relaxed_field > WEAK_FIELD_MAXIMUM_MEGAGAUSS
            if relaxed_strong and transitions is None:
                data.require(data.h2db_balmer_subset)
                transitions = read_h2db_transition_database(data.h2db_balmer_subset)
                energies = read_h2db_energy_database(data.h2db_balmer_subset)
            structure_physics = MagneticPhysics(
                transitions, energies,
                include_molecular_absorption=molecules, h2_h2_cia_table=cia,
                include_rwa_photoionization=config.include_rwa_photoionization,
                include_magnetic_eos=config.include_magnetic_eos,
                include_centered_motion=config.include_centered_motion,
                include_cyclotron_absorption=config.include_cyclotron_absorption,
                lyman_transitions=lyman,
                line_regime="h2db" if relaxed_strong else "linear-zeeman",
            )
            structure_hooks = magnetic_structure_hooks(
                relaxed_field, structure_physics, config.effective_temperature
            )
            if relaxed_field >= CONVECTION_SUPPRESSION_FIELD_MEGAGAUSS and config.mixing_length_alpha is None:
                mixing_length_alpha = None
        base = compute_da(
            DAConfig(
                effective_temperature=config.effective_temperature,
                logg=config.logg,
                quality=config.quality,
                include_molecules=molecules,
                mixing_length_alpha=mixing_length_alpha,
                balmer_self_broadening_prescription=self_broadening,
                # DAH keeps the historical uniform DA mesh until its own
                # magnetic synthesis adopts the flux-conserving numerics.
                photospheric_depth_concentration=0.0,
            ),
            np.asarray([4_000.0, 5_000.0]),
            data=data,
            initial_atmosphere=initial_atmosphere,
            iteration_callback=iteration_callback,
            structure_hooks=structure_hooks,
        )
        atmosphere = atmosphere_with_model_request_fingerprint(
            base.atmosphere, request_fingerprint
        )
        structure_description = (
            ("nonmagnetic DA structure; " if structure_hooks is None else
             f"structure relaxed in a uniform {relaxed_field:g}-MG field of unknown direction; ")
            + str(base.metadata["convection"])
        )
    convergence_status = warn_if_atmosphere_not_converged(atmosphere, "DAH")
    spectrum = synthesize_magnetic_hydrogen_spectrum(
        atmosphere,
        wave,
        cells,
        physics,
        polarized_transfer=config.polarized_transfer,
        n_angle=resolution.n_angle,
        progress=progress,
        return_stokes=config.return_stokes,
    )
    geometry_metadata = {}
    if custom_cells is not None:
        geometry_metadata = {
            "surface_geometry_source": "surface_cells",
            "surface_geometry_sha256": _surface_cells_sha256(cells),
            "structure_geometry_sha256": _surface_cells_sha256(cells, structure_only=True),
        }
        spectrum = replace(spectrum, metadata={**spectrum.metadata, **geometry_metadata,
            "surface_field_ray_cosine": cells.field_ray_cosine.tolist(),
            "surface_ray_mu": cells.ray_mu.tolist(),
            "surface_field_azimuth_rad": (None if cells.field_azimuth_rad is None
                                          else cells.field_azimuth_rad.tolist()),
            "surface_field_bounds_megagauss": cells.field_bounds_megagauss,
            "surface_field_bounds_exact": cells.field_bounds_exact,
        })
    if custom_geometry:
        disk_quadrature = f"{cells.projected_weight.size} caller-supplied surface cells"
    elif config.disk_component_drift_angstrom is not None:
        disk_quadrature = (
            f"{np.unique(cells.field_strength_megagauss).size} field bins with Balmer-component drift "
            f"target {config.disk_component_drift_angstrom:g} A (estimated); "
            f"{cells.projected_weight.size} limb rays"
        )
    elif config.field_geometry == "dipole" and config.disk_field_bins is not None:
        disk_quadrature = f"{cells.projected_weight.size} equal-weight field bins"
    else:
        disk_quadrature = f"{cells.projected_weight.size} cells"
    return ModelResult(
        "DAH",
        atmosphere,
        spectrum,
        config,
        {
            **geometry_metadata,
            "preset": "DAH-optical-stokes-v1" if config.return_stokes else "DAH-optical-v4",
            "atmosphere_structure": structure_description,
            "structure_field_megagauss": (
                0.0 if config.relaxed_structure_field_megagauss is None or not relax_atmosphere
                else float(config.relaxed_structure_field_megagauss)
            ),
            "visible_mean_field_megagauss": structure_field,
            "equilibrium_certificate_scope": (
                "nonmagnetic DA structure; magnetic spectrum is post-processed"
                if config.relaxed_structure_field_megagauss is None
                else "structure relaxed in one uniform field; magnetic spectrum per cell on it"
            ),
            "balmer_profile": "kurucz-griem",
            "normalize_balmer_strength": True,
            "maximum_visible_field_megagauss": maximum_field,
            "visible_field_bounds_exact": cells.field_bounds_exact,
            "visible_field_bounds_megagauss": cells.field_bounds_megagauss,
            "maximum_synthesis_cell_field_megagauss": float(np.max(cells.field_strength_megagauss)),
            "disk_distinct_field_bins": int(np.unique(cells.field_strength_megagauss).size),
            "disk_limb_bins_per_field": (
                DRIFT_RESOLVED_LIMB_BINS if config.disk_component_drift_angstrom is not None else None
            ),
            "disk_quadrature": disk_quadrature,
            "convection": (
                "suppressed; radiative equilibrium"
                if mixing_length_alpha is None
                else f"ML2/alpha={mixing_length_alpha:g}"
            ),
            "convection_policy": (
                "automatic: radiative at B >= "
                f"{CONVECTION_SUPPRESSION_FIELD_MEGAGAUSS:g} MG"
                if config.mixing_length_alpha is None
                else "explicit"
            ),
            "balmer_self_broadening": "omitted",
            "line_physics": spectrum.metadata["magnetic_line_regime"],
            "transfer": spectrum.metadata["polarized_transfer"],
            "domain_notes": _domain_notes(config, cells, strong, custom_surface_cells=custom_geometry),
            "atmosphere_convergence_status": convergence_status,
            "model_request_fingerprint": request_fingerprint,
            "limitations": (
                "one structure shared by all surface cells; "
                "zero-field Stark profiles on H2db components; no "
                "magnetic Lyman/Paschen data; no moving-atom (decentered) "
                "states; H13+ omitted above 1 MG"
            ),
        },
    )


__all__ = [
    "CONVECTION_SUPPRESSION_FIELD_MEGAGAUSS",
    "DAH_PAPER_PRESCRIPTION",
    "DAHConfig",
    "RWA_VALIDATED_FIELD_MEGAGAUSS",
    "compute_dah",
    "dah_surface_cells",
    "paper_dah_config",
    "structure_field_megagauss",
]
