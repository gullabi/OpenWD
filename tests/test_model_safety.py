from dataclasses import replace
import warnings

import numpy as np
import pytest

from wd_spectra.atmosphere import Atmosphere, gray_helium_atmosphere
from wd_spectra._convergence import equilibrium_certificate
from wd_spectra.models import (
    AtmosphereConvergenceWarning,
    DBConfig,
    DZConfig,
    ModelData,
    ModelResult,
    atmosphere_convergence_status,
    load_atmosphere_checkpoint,
    save_model_result,
)
from wd_spectra.models import stellar
from wd_spectra.models.common import (
    atmosphere_matches_model_request,
    atmosphere_with_model_request_fingerprint,
    model_request_fingerprint,
    warn_if_atmosphere_not_converged,
)
from wd_spectra.spectrum import Spectrum


def test_dz_default_lyman_data():
    assert DZConfig().lyman_profile_source == "stark"


def _atmosphere(metadata=None):
    # A real EOS state is required to test a same-physics checkpoint round trip.
    return replace(gray_helium_atmosphere(10000.,8.,n_depth=3),
                   metadata={} if metadata is None else dict(metadata))


def _certified_metadata():
    """Synthetic passing diagnostics for API wiring tests, not a model run."""
    data = dict(radiative_equilibrium_converged=True,
        radiative_equilibrium_solver_converged=True,
        maximum_all_depth_total_flux_residual=1e-5,
        maximum_relative_cell_energy_balance_residual=1e-5,
        temperature_correction_measured=True,
        radiative_equilibrium_maximum_log_temperature_correction=1e-5,
        electron_scattering_source_final_maximum_relative_residual=1e-12,
        lower_boundary_absorption_escape_bound=1e-5)
    data['equilibrium_certificate']=equilibrium_certificate(data)
    return data


def _spectrum():
    return Spectrum(
        wavelength_angstrom=np.array([4_000.0, 5_000.0]),
        surface_flux_lambda=np.array([1.0, 2.0]),
        metadata={},
    )


def test_model_request_fingerprint_is_order_independent_and_request_scoped(
    tmp_path,
):
    data = ModelData(tmp_path)
    first = model_request_fingerprint(
        "DZ",
        DZConfig(abundances={"Ca": -8.0, "Mg": -7.0}),
        data,
    )
    reordered = model_request_fingerprint(
        "DZ",
        DZConfig(abundances={"Mg": -7.0, "Ca": -8.0}),
        data,
    )
    changed = model_request_fingerprint(
        "DZ",
        DZConfig(abundances={"Ca": -8.1, "Mg": -7.0}),
        data,
    )

    assert first["sha256"] == reordered["sha256"]
    assert first["sha256"] != changed["sha256"]


def test_only_an_exact_fingerprint_authorizes_direct_resume(tmp_path):
    data = ModelData(tmp_path)
    requested = model_request_fingerprint("DB", DBConfig(effective_temperature=10000.), data)
    other = model_request_fingerprint(
        "DB", DBConfig(mixing_length_alpha=0.8), data
    )
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere({"checkpoint_composition_verified": True}), requested
    )

    assert atmosphere_matches_model_request(checkpoint, requested)
    assert not atmosphere_matches_model_request(checkpoint, other)
    tampered = replace(
        checkpoint,
        metadata={
            **checkpoint.metadata,
            "model_request_fingerprint": {
                **requested,
                "data_root": "/different/data",
            },
        },
    )
    assert not atmosphere_matches_model_request(tampered, requested)
    assert not atmosphere_matches_model_request(
        _atmosphere({"checkpoint_composition_verified": True}), requested
    )


def test_replacing_table_in_place_invalidates_checkpoint_even_with_same_mtime(tmp_path):
    import os

    data = ModelData(tmp_path)
    table = data.helium_i_stark
    table.parent.mkdir(parents=True)
    table.write_bytes(b"version A")
    config = DBConfig(effective_temperature=10000.)
    original = model_request_fingerprint("DB", config, data)
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere(_certified_metadata()), original
    )
    timestamps = table.stat()
    table.write_bytes(b"version B")
    os.utime(table, ns=(timestamps.st_atime_ns, timestamps.st_mtime_ns))
    changed = model_request_fingerprint("DB", config, data)
    assert not atmosphere_matches_model_request(checkpoint, changed)
    fixed = stellar.fixed_synthesis_atmosphere(checkpoint, changed)
    assert atmosphere_convergence_status(fixed) == "unconverged"


def test_added_and_removed_tables_change_data_identity(tmp_path):
    from wd_spectra._provenance import model_data_identity

    data = ModelData(tmp_path)
    data.cache.mkdir()
    original = model_data_identity(data)
    table = data.cache / "new-table.dat"
    table.write_bytes(b"new")
    assert model_data_identity(data) != original
    table.unlink()
    assert model_data_identity(data) == original


def test_undoubled_microfields_invalidate_doubled_physics_checkpoints(
    monkeypatch, tmp_path
):
    from wd_spectra.models import common

    data = ModelData(tmp_path)
    config = DBConfig(effective_temperature=10000.)
    with monkeypatch.context() as historical:
        historical.setattr(
            common, "_MODEL_PHYSICS_REVISION",
            "openwd-0.1.3-cold-local-energy-and-domain-v3",
        )
        old = model_request_fingerprint("DB", config, data)
    requested = model_request_fingerprint("DB", config, data)
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere({"checkpoint_composition_verified": True}), old
    )
    assert requested["physics_revision"] != old["physics_revision"]
    assert not atmosphere_matches_model_request(checkpoint, requested)


@pytest.mark.parametrize("family,previous_revision", [
    ("DA", "hydrogen-stark-density-floor-2026-10-05"),
    ("DAB", "hydrogen-stark-density-floor-2026-10-05:default-feii-kurucz-uv-2026-10-12:neutral-trace-h-metal-widths-2026-10-12:helium-reos3-c1-2026-10-23:normalized-metal-levels-2026-10-24"),
    ("DAO", "hydrogen-stark-density-floor-2026-10-05"),
    ("DAH", "dah-rwa-magnetic-eos-v5:hydrogen-stark-density-floor-2026-10-05"),
    ("DZ", "metal-audit-2026-09-30:hydrogen-stark-density-floor-2026-10-05:default-crii-kurucz-2026-10-08:kurucz-electron-stark-2026-10-11:si-ii-he-unified-2026-10-11:si-ii-kurucz-transitions-2026-10-12:metal-microfield-hosts-2026-10-12:default-feii-kurucz-uv-2026-10-12:neutral-trace-h-metal-widths-2026-10-12:cool-dz-release-2026-10-23:rap-absolute-grid-2026-10-23:normalized-metal-levels-2026-10-24"),
    ("DAZ", "metal-audit-2026-09-30:hydrogen-stark-density-floor-2026-10-05:default-crii-kurucz-2026-10-08:kurucz-electron-stark-2026-10-11:barklem-neutral-h-2026-10-12:si-ii-kurucz-transitions-2026-10-12:default-feii-kurucz-uv-2026-10-12:normalized-metal-levels-2026-10-24"),
])
def test_hydrogen_full_dissolution_invalidates_previous_family_requests(
    family, previous_revision, monkeypatch, tmp_path
):
    from wd_spectra.models import common

    data = ModelData(tmp_path)
    config = {"effective_temperature": 10000.0, "logg": 8.0}
    with monkeypatch.context() as historical:
        historical.setitem(common._MODEL_FAMILY_PHYSICS_REVISIONS,
                           family, previous_revision)
        old = model_request_fingerprint(family, config, data)
    requested = model_request_fingerprint(family, config, data)
    assert requested["physics_revision"] != old["physics_revision"]
    assert "hydrogen-full-dissolution-2026-10-27" in requested["physics_revision"].split(":")
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere(_certified_metadata()), old,
    )
    assert not atmosphere_matches_model_request(checkpoint, requested)


@pytest.mark.parametrize("family", ["DA", "DAB", "DAO", "DAH", "DZ", "DAZ"])
@pytest.mark.parametrize("removed_revision", [
    "hydrogen-full-dissolution-2026-10-27",
    "montreal-h-radius-ali-griem-2026-10-27",
])
def test_combined_hydrogen_request_rejects_each_single_change_checkpoint(
    family, removed_revision, monkeypatch, tmp_path
):
    from wd_spectra.models import common

    data = ModelData(tmp_path)
    config = {"effective_temperature": 10000.0, "logg": 8.0}
    requested = model_request_fingerprint(family, config, data)
    for token in ("hydrogen-full-dissolution-2026-10-27",
                  "montreal-h-radius-ali-griem-2026-10-27"):
        assert token in requested["physics_revision"]
    with monkeypatch.context() as historical:
        previous_revision = common._MODEL_FAMILY_PHYSICS_REVISIONS[family].replace(
            ":" + removed_revision, ""
        )
        historical.setitem(common._MODEL_FAMILY_PHYSICS_REVISIONS, family, previous_revision)
        previous = model_request_fingerprint(family, config, data)
    assert previous["code_sha256"] == requested["code_sha256"]
    assert previous["data_sha256"] == requested["data_sha256"]
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere(_certified_metadata()), previous,
    )
    assert atmosphere_matches_model_request(checkpoint, previous)
    assert not atmosphere_matches_model_request(checkpoint, requested)


@pytest.mark.parametrize("family,previous_revision", [
    ("DAB", "hydrogen-stark-density-floor-2026-10-05"),
    ("DQ", "helium-reos3-c1-2026-10-23"),
    ("DZ", "metal-audit-2026-09-30:hydrogen-stark-density-floor-2026-10-05:default-crii-kurucz-2026-10-08:kurucz-electron-stark-2026-10-11:si-ii-he-unified-2026-10-11:si-ii-kurucz-transitions-2026-10-12:metal-microfield-hosts-2026-10-12"),
    ("DAZ", "metal-audit-2026-09-30:hydrogen-stark-density-floor-2026-10-05:default-crii-kurucz-2026-10-08:kurucz-electron-stark-2026-10-11:barklem-neutral-h-2026-10-12:si-ii-kurucz-transitions-2026-10-12"),
    ("D6", "metal-audit-2026-09-30"),
])
def test_uv_atomic_revision_invalidates_previous_family_requests(
    family, previous_revision, monkeypatch, tmp_path
):
    from wd_spectra.models import common

    data = ModelData(tmp_path)
    config = {"effective_temperature": 10000.0, "logg": 8.0}
    with monkeypatch.context() as historical:
        historical.setitem(common._MODEL_FAMILY_PHYSICS_REVISIONS,
                           family, previous_revision)
        old = model_request_fingerprint(family, config, data)
    requested = model_request_fingerprint(family, config, data)
    # Isolate the explicit physics revision from existing code/table hashes.
    assert requested["code_sha256"] == old["code_sha256"]
    assert requested["data_sha256"] == old["data_sha256"]
    assert requested["physics_revision"] != old["physics_revision"]
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere(_certified_metadata()), old,
    )
    assert atmosphere_matches_model_request(checkpoint, old)
    assert not atmosphere_matches_model_request(checkpoint, requested)
    fixed = stellar.fixed_synthesis_atmosphere(checkpoint, requested)
    assert not fixed.metadata["fixed_synthesis_request_verified"]
    assert atmosphere_convergence_status(fixed) == "unconverged"


def test_unconverged_and_unknown_atmospheres_warn_without_blocking():
    unconverged = _atmosphere(
        {
            "radiative_equilibrium_converged": False,
            "maximum_all_depth_total_flux_residual": 0.12,
        }
    )
    with pytest.warns(
        AtmosphereConvergenceWarning,
        match="did not converge.*maximum all-depth flux residual=1.200e-01",
    ):
        assert (
            warn_if_atmosphere_not_converged(unconverged, "DB")
            == "unconverged"
        )

    with pytest.warns(AtmosphereConvergenceWarning, match="does not record"):
        assert warn_if_atmosphere_not_converged(_atmosphere(), "DB") == "unknown"


def test_converged_atmosphere_does_not_warn():
    atmosphere = _atmosphere(_certified_metadata())
    with warnings.catch_warnings():
        warnings.simplefilter("error", AtmosphereConvergenceWarning)
        assert warn_if_atmosphere_not_converged(atmosphere, "DB") == "converged"
    assert atmosphere_convergence_status(atmosphere) == "converged"


def test_checkpoint_round_trip_preserves_request_fingerprint(tmp_path):
    data = ModelData(tmp_path)
    fingerprint = model_request_fingerprint("DB", DBConfig(effective_temperature=10000.), data)
    atmosphere = atmosphere_with_model_request_fingerprint(
        _atmosphere({"radiative_equilibrium_converged": True}), fingerprint
    )
    result = ModelResult("DB", atmosphere, _spectrum(), DBConfig(), {})

    output = save_model_result(result, tmp_path / "saved")
    restored = load_atmosphere_checkpoint(
        output / "atmosphere.npz",
        10_000.0,
        8.0,
        "helium",
    )

    assert atmosphere_matches_model_request(restored, fingerprint)
    assert restored.metadata["radiative_equilibrium_converged"] is True


def test_compute_db_warns_and_returns_an_unconverged_exploratory_result(
    monkeypatch, tmp_path
):
    captured = {}
    partial = _atmosphere({"radiative_equilibrium_converged": False})
    monkeypatch.setattr(stellar, "_helium_tables", lambda data: (object(), object()))
    # The dense-helium screen solves a real atmosphere (~10 s); its own tests cover it.
    monkeypatch.setattr(stellar, "_refuse_dense_helium_photosphere", lambda config, data: None)

    def fake_relaxation(*args, **kwargs):
        captured.update(kwargs)
        return partial

    monkeypatch.setattr(
        stellar, "radiative_equilibrium_helium_atmosphere", fake_relaxation
    )
    monkeypatch.setattr(stellar, "synthesize_helium_spectrum", lambda *a, **k: _spectrum())

    with pytest.warns(AtmosphereConvergenceWarning):
        result = stellar.compute_db(
            DBConfig(quality="quick"),
            np.array([4_000.0, 5_000.0]),
            data=ModelData(tmp_path),
        )

    assert result.atmosphere.metadata["radiative_equilibrium_converged"] is False
    assert result.metadata["atmosphere_convergence_status"] == "unconverged"
    assert captured["resume_supplied_structure_in_formal_flux_phase"] is False
    assert captured["initial_gas_pressure"] is None
    assert captured["initial_rosseland_optical_depth"] is None


def test_compute_db_exact_fingerprint_controls_direct_resume(monkeypatch, tmp_path):
    data = ModelData(tmp_path)
    config = DBConfig(effective_temperature=10000., quality="quick")
    fingerprint = model_request_fingerprint("DB", config, data)
    checkpoint = atmosphere_with_model_request_fingerprint(
        _atmosphere(_certified_metadata()), fingerprint
    )
    captured = {}
    monkeypatch.setattr(stellar, "_helium_tables", lambda data: (object(), object()))
    # The dense-helium screen solves a real atmosphere (~10 s); its own tests cover it.
    monkeypatch.setattr(stellar, "_refuse_dense_helium_photosphere", lambda config, data: None)

    def fake_relaxation(*args, **kwargs):
        captured.update(kwargs)
        return replace(
            checkpoint,
            metadata={
                **checkpoint.metadata,
                "radiative_equilibrium_converged": True,
            },
        )

    monkeypatch.setattr(
        stellar, "radiative_equilibrium_helium_atmosphere", fake_relaxation
    )
    monkeypatch.setattr(stellar, "synthesize_helium_spectrum", lambda *a, **k: _spectrum())

    stellar.compute_db(
        config,
        np.array([4_000.0, 5_000.0]),
        data=data,
        initial_atmosphere=checkpoint,
    )

    assert captured["resume_supplied_structure_in_formal_flux_phase"] is True
    np.testing.assert_array_equal(
        captured["initial_gas_pressure"], checkpoint.gas_pressure
    )
    np.testing.assert_array_equal(
        captured["initial_rosseland_optical_depth"],
        checkpoint.rosseland_optical_depth,
    )


def _save_cool_hydrogen_checkpoint(path, metadata):
    import json

    temperature = np.geomspace(3500.0, 7000.0, 12)
    pressure = np.geomspace(1.0e3, 1.0e7, 12)
    np.savez(
        path,
        effective_temperature=5000.0,
        logg=8.0,
        temperature=temperature,
        gas_pressure=pressure,
        column_mass=pressure / 1.0e8,
        rosseland_optical_depth=np.geomspace(1.0e-5, 1.0e2, 12),
        atmosphere_metadata_json=json.dumps(metadata),
    )


def test_hydrogen_checkpoint_reload_keeps_recorded_molecular_chemistry(tmp_path):
    path = tmp_path / "cool-da.npz"
    _save_cool_hydrogen_checkpoint(path, {
        "includes_molecular_equilibrium": True,
        "negative_hydrogen_in_charge_equilibrium": True,
        "trihydrogen_ion_partition_model": "neale-tennyson-1995",
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        restored = load_atmosphere_checkpoint(path, 5000.0, 8.0, "hydrogen")
    state = restored.hydrogen_lte_state
    assert state.molecular_hydrogen_density is not None
    assert np.all(state.molecular_hydrogen_density > 0.0)
    assert state.trihydrogen_ion_density is not None
    assert np.any(state.trihydrogen_ion_density > 0.0)
    assert "checkpoint_changed_requires_relaxation" not in restored.metadata

    # An explicit choice still overrides the record and invalidates it.
    atomic = load_atmosphere_checkpoint(
        path, 5000.0, 8.0, "hydrogen", include_molecules=False,
        include_negative_hydrogen=False, trihydrogen_ion_partition_model=None,
    )
    assert atomic.hydrogen_lte_state.molecular_hydrogen_density is None
    assert atomic.metadata["checkpoint_changed_requires_relaxation"]


def test_hydrogen_checkpoint_without_chemistry_record_warns(tmp_path):
    path = tmp_path / "unrecorded.npz"
    _save_cool_hydrogen_checkpoint(path, {})
    with pytest.warns(RuntimeWarning, match="does not record its molecular chemistry"):
        restored = load_atmosphere_checkpoint(path, 5000.0, 8.0, "hydrogen")
    assert restored.hydrogen_lte_state.molecular_hydrogen_density is None


def test_hydrogen_checkpoint_reload_reads_saved_run_chemistry_keys(tmp_path):
    # atmosphere.npz written by run_model records the chemistry under these
    # radiative-equilibrium keys, with DAConfig.include_molecules=None.
    path = tmp_path / "run-model-da.npz"
    _save_cool_hydrogen_checkpoint(path, {
        "includes_molecular_equilibrium": True,
        "radiative_equilibrium_includes_negative_hydrogen_charge_equilibrium": True,
        "radiative_equilibrium_h3plus_partition_model": "neale-tennyson-1995",
        "model_request_fingerprint": {"config": {"include_molecules": None}},
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        restored = load_atmosphere_checkpoint(path, 5000.0, 8.0, "hydrogen")
    assert np.any(restored.hydrogen_lte_state.trihydrogen_ion_density > 0.0)
    assert "checkpoint_changed_requires_relaxation" not in restored.metadata
