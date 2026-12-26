"""Offline re-capture of the DAH controls after the centred-motion mass ratio was limited to n <= 5.

Every control is re-synthesized on its unchanged frozen structure and wavelength
grid exactly as its test does, and written to a new directory together with
manifest.json (hashes, largest change from the previous control).  Never run by
tests or CI.

Usage: PYTHONPATH=src python research/capture_centered_mass_controls.py NEW_DIRECTORY
"""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import test_dah_cyclotron as cyclotron  # noqa: E402
import test_dah_paper as paper  # noqa: E402
from wd_spectra._provenance import model_data_identity, numerical_code_identity  # noqa: E402
from wd_spectra.models.common import ModelData  # noqa: E402

PREVIOUS = "dafa7c26b0ab61bf7438f13d6fa2f5f4ac51c4a8"  # holds the controls before the change
CURRENT = "tests/data/approved_regressions/current/"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def default_star(key, wavelength):
    config = paper.default_config(key)
    result = paper.compute_dah(config, wavelength, initial_atmosphere=paper.frozen_atmosphere(key, config),
                               relax_atmosphere=False)
    return {"surface_flux": result.spectrum.surface_flux_lambda}


def cyclotron_off(wavelength):
    data = ModelData.default().h2db_balmer_subset
    physics = cyclotron.MagneticPhysics(
        cyclotron.read_h2db_transition_database(data), cyclotron.read_h2db_energy_database(data),
        include_rwa_photoionization=True, include_magnetic_eos=True, line_regime="h2db",
        include_cyclotron_absorption=False)
    spectrum = cyclotron.synthesize_magnetic_hydrogen_spectrum(
        cyclotron.gray_hydrogen_atmosphere(17_000.0, 8.0, n_depth=24, correlated_microfields=True), wavelength,
        cyclotron.uniform_field_surface_cells(300.0, field_angle_deg=40.0, signed_geometry=True), physics,
        return_stokes=True, polarized_transfer="full-stokes-iquv")
    return {"I": spectrum.surface_flux_lambda, "V": spectrum.surface_flux_v_lambda}


output = Path(sys.argv[1])
output.mkdir()  # refuses an existing directory
warnings.simplefilter("ignore")
manifest = {
    "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "code_sha256": numerical_code_identity(),
    "data_sha256": model_data_identity(ModelData.default()),
    "controls": {},
}
for name in [f"dah-default-{key}" for key in paper.TARGETS] + ["dah-cyclotron-off-300mg"]:
    previous = subprocess.check_output(["git", "show", f"{PREVIOUS}:{CURRENT}{name}.npz"], cwd=ROOT)
    old = np.load(io.BytesIO(previous))
    if name.startswith("dah-default-"):
        key = name[len("dah-default-"):]
        new = default_star(key, old["wavelength"])
        structure = sha256((paper.DATA / paper.TARGETS[key]["reference_file"]).read_bytes())
    else:
        new = cyclotron_off(old["wavelength"])
        structure = "gray atmosphere built by the test"
    flux = "surface_flux" if "surface_flux" in new else "I"
    path = output / f"{name}.npz"
    np.savez_compressed(path, wavelength=old["wavelength"], **new)
    manifest["controls"][name] = {
        "frozen_structure_sha256": structure,
        "previous_sha256": sha256(previous),
        "sha256": sha256(path.read_bytes()),
        "largest_relative_change": float(np.max(np.abs(new[flux] / old[flux] - 1.0))),
    }
    print(name, manifest["controls"][name]["largest_relative_change"], flush=True)
(output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
