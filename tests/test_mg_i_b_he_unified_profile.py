"""Attachment of the computed Mg I b--He unified profiles to the Mg b triplet."""
from wd_spectra.metals import (
    atomic_database_with_mg_i_b_he_unified_profile,
    read_stout_atomic_database,
)
from wd_spectra.models.common import ModelData

DATA = ModelData.default()


def test_attaches_only_the_triplet():
    atomic = read_stout_atomic_database(DATA.stout, elements=("Mg",), maximum_charge=1)
    out = atomic_database_with_mg_i_b_he_unified_profile(atomic, DATA.mg_i_b_he_unified_profiles)
    tagged = [t for t in out.ions["Mg", 0].transitions if t.helium_unified_profile is not None]
    centers = sorted(round(t.wavelength_vacuum_angstrom, 1) for t in tagged)
    assert centers == [5168.8, 5174.1, 5185.0]
    assert sorted(t.helium_unified_profile.component for t in tagged) == [0, 1, 2]
