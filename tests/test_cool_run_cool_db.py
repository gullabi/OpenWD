"""The dense-helium recipe: one command set at every Teff, bundled inputs."""
import hashlib
from wd_spectra._cool import run_cool_db
from wd_spectra._cool.run_cool_db import commands


def test_dense_recipe_has_no_temperature_switch_or_supplied_state(tmp_path):
    low, audit = commands(5000, tmp_path)
    high, _ = commands(8000, tmp_path)
    assert [x.replace("5000", "8000") for x in low] == high
    assert not any("resume" in x or "predictor" in x or "refine-atmosphere" in x or "checkpoint" in x
                   for x in low + audit)
    assert low[1:3] == ["-m", "wd_spectra._cool.dense_db_driver"]
    assert audit[1:3] == ["-m", "wd_spectra._cool.audit_dense_spectrum"]


def test_bundled_hnc_cache_is_the_qualified_generated_table():
    table = run_cool_db.INTERACTION_TABLE
    assert hashlib.sha256(table.read_bytes()).hexdigest() == "b72c73cec42f5f2661742bb9a4051283abc36185f5059d213d4ab0db2c8607f4"
    assert run_cool_db.HELIUM_MINUS_TABLE.is_file()


def _run_with_audit_result(monkeypatch, tmp_path, qualified, *extra):
    import json
    import sys

    def fake_run(command, check):
        if command[2] == "wd_spectra._cool.audit_dense_spectrum":
            audit = tmp_path / "audit" / "5000"
            audit.mkdir(parents=True)
            (audit / "qualification.json").write_text(json.dumps({"numerically_qualified": qualified}))

    monkeypatch.setattr(run_cool_db.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_cool_db", "5000", "--output-root", str(tmp_path), *extra])
    run_cool_db.main()


def test_unqualified_model_fails_unless_explicitly_allowed(monkeypatch, tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="qualification FAILED"):
        _run_with_audit_result(monkeypatch, tmp_path / "strict", False)
    _run_with_audit_result(monkeypatch, tmp_path / "allowed", False, "--allow-unqualified")
    _run_with_audit_result(monkeypatch, tmp_path / "passed", True)
