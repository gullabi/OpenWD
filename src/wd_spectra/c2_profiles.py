"""Tabulated C2 opacity of the DQ model and the Swan density shift.

The DQ opacity (:mod:`wd_spectra._dq.opacity`) takes the Swan (d-a) bands
from a line list and every other C2 system from the binned ExoMol 8states
table, ``c2-8states-r15000.npz``. That table stores the total and the Swan
cross sections, plus a Swan component in which each line is spread over the
half-J cells of its rotational branch (:mod:`wd_spectra.c2_overlap`). The
non-Swan opacity is evaluated as

    interp(total - Swan + Swan_overlap) - interp(Swan_overlap),

which differs from interp(total - Swan) only by floating-point rounding
(about 1e-11). This form is kept so that DQ spectra stay identical to the
approved regression fixtures. The overlap Swan component itself does not
enter the opacity.
"""

from dataclasses import replace
import numpy as np


class C2RotationalProfiles:
    """Tabulated C2 cross sections with the rotational-overlap Swan component.

    ``component="total"`` interpolates total - Swan + Swan_overlap and
    ``component="swan"`` interpolates Swan_overlap, both with the table's own
    temperature and wavelength interpolation.
    """

    def __init__(self, table, *, component="total"):
        overlap = table.swan_rotational_overlap_cross_section
        if overlap is None:
            raise ValueError(
                "C2 table lacks rotational_overlap data; rebuild with "
                "python tools/build_c2_opacity.py --output NEW_PATH"
            )
        if component not in ("total", "swan"):
            raise ValueError("unknown C2 opacity component")
        cross = (
            overlap
            if component == "swan"
            else table.cross_section - table.swan_cross_section + overlap
        )
        self.table = replace(
            table,
            cross_section=cross,
            swan_cross_section=overlap,
            swan_rotational_overlap_cross_section=None,
        )

    def cross_section(self, wavelength, temperature):
        """Cross section per molecule (cm^2), one column per temperature."""
        w, t = map(lambda a: np.asarray(a, dtype=float), (wavelength, temperature))
        if w.ndim != 1 or t.ndim != 1:
            raise ValueError("invalid molecular opacity wavelength/layer arrays")
        return self.table.cross_section_for_wavelength_temperature(w, t)


def swan_density_shift_wavenumber(mass_density):
    """Blouin & Dufour 2019: Delta E[eV]=0.2*rho[g/cm3], blueward.

    An empirical published band-energy prescription, not a new fitted
    coefficient and not a complete dense-fluid molecular equation of state.
    """
    rho = np.asarray(mass_density, dtype=float)
    if np.any(~np.isfinite(rho)) or np.any(rho < 0):
        raise ValueError("finite nonnegative density required for Swan shift")
    return 0.2 * rho * 8065.543937
