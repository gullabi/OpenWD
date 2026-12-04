"""Checksum of the external HITRAN H2-He CIA table used by molecular DAB models.

The table is not bundled (see docs/installation.md#external-data). `run_model`
refuses a table whose SHA-256 differs from the pinned value; nothing is
downloaded, modified or substituted. ``python -m
wd_spectra._cool.molecular_dab_data`` checks the copy in the directory named
by ``OPENWD_RESEARCH_DATA`` (default: the ``molecular-opacity`` directory of
the package data cache).
"""
import hashlib
import os
from pathlib import Path
from wd_spectra.models.common import ModelData

FILENAME = "H2-He_2011.cia"
SHA256 = {
    FILENAME: "4f0eb9cd69a1c383f53a1431495bae0c01a30a41cc1b8433c2d726763ff45431",
}


def data_directory():
    """``OPENWD_RESEARCH_DATA``, else the package data cache's molecular-opacity directory."""
    return Path(os.environ.get("OPENWD_RESEARCH_DATA",
        ModelData.default().cache / "molecular-opacity")).expanduser().resolve()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory):
    """Check every pinned table in ``directory``; raise on a missing or different file."""
    for name, expected in SHA256.items():
        path = Path(directory) / name
        if file_sha256(path) != expected:
            raise ValueError(f"{path}: differs from the checksum-pinned table; no replacement used")
        print(f"Verified {name}: {expected}", flush=True)


if __name__ == "__main__":
    verify(data_directory())
