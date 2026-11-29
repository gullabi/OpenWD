"""The external H2-He CIA table check fails closed and finds its directory explicitly."""
import hashlib
import pytest
from wd_spectra._cool import molecular_dab_data


def test_data_path_is_explicit_and_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENWD_RESEARCH_DATA", raising=False)
    expected = molecular_dab_data.data_directory()
    monkeypatch.chdir(tmp_path)
    assert molecular_dab_data.data_directory() == expected
    monkeypatch.setenv("OPENWD_RESEARCH_DATA", str(tmp_path / "tables"))
    assert molecular_dab_data.data_directory() == tmp_path / "tables"


def test_external_data_check_fails_closed(monkeypatch, tmp_path):
    payload = b"unit-test table, not physical data"
    monkeypatch.setattr(molecular_dab_data, "SHA256", {"table": hashlib.sha256(payload).hexdigest()})
    with pytest.raises(FileNotFoundError):
        molecular_dab_data.verify(tmp_path)
    (tmp_path / "table").write_bytes(payload)
    molecular_dab_data.verify(tmp_path)
    (tmp_path / "table").write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        molecular_dab_data.verify(tmp_path)
