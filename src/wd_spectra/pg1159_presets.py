"""Fixed composition and model-atom presets of the PG 1159 model.

:data:`PG1424_PUBLISHED_MASS_FRACTIONS` is the default composition of
:class:`~wd_spectra.PG1159Config`.  The C/O term-atom sizes and the
structural line-velocity stencil are used by :mod:`wd_spectra._pg1159_builder`
for every PG 1159 model.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final, Mapping


# Opacity-sampled velocity stencil used only by the expensive He/C/O
# structural transfer.  The final displayed spectrum uses its independent
# fine wavelength grid.  This retains the thermal core and representative
# inner/far-wing samples without a dense stencil on every one of several
# thousand formal metal components.
PG1159_STRUCTURE_LINE_VELOCITY_SAMPLES_KMS: Final[tuple[float, ...]] = (
    -600.0,
    -150.0,
    -40.0,
    -10.0,
    0.0,
    10.0,
    40.0,
    150.0,
    600.0,
)

# Werner, Rauch & Kruk (2015), Table 1.  The rounded values are normalized
# once by the model builder because the listed He/C/O fractions already sum
# to unity before the trace species are added.
PG1424_PUBLISHED_MASS_FRACTIONS: Final[Mapping[str, float]] = MappingProxyType(
    {
        "He": 0.52,
        "C": 0.45,
        "O": 0.03,
        "F": 5.0e-5,
        "Ne": 1.0e-2,
        "Si": 2.0e-4,
        "P": 3.2e-5,
        "S": 1.0e-4,
        "Ar": 6.0e-5,
        "Fe": 1.3e-3,
    }
)

# Charge is zero based: charge 2 is C III/O III, charge 5 is O VI, etc.
PG1159_BEST_LINE_ATOM_COUNTS: Final[Mapping[str, Mapping[int, int]]] = (
    MappingProxyType(
        {
            # The public file has 105 apparent C III entries only if its eight
            # RDI autoionizing states with tabulated level energies are
            # incorrectly promoted as ordinary
            # bound levels.  TMAP eliminates those LTE states from the rate
            # equations (Werner et al. 2003, Sect. 3.2), leaving 97 usable
            # explicit public terms.  All 745 RBB records remain available to
            # the formal line representation.
            "C": MappingProxyType({2: 97, 3: 54, 4: 1}),
            # At least fourteen explicit O VI terms are needed: nine terms
            # leave the public n=5 formal levels attached to an O VII LTE
            # reservoir and create false FUV emission.  The production
            # builder then expands O VI to the 54 terms of
            # pg1159_oxygen.EXTENDED_OVI_LEVELS_PER_CHARGE.
            "O": MappingProxyType({2: 47, 3: 83, 4: 105, 5: 14, 6: 1}),
        }
    )
)

def mutable_atom_counts(
    counts: Mapping[str, Mapping[int, int]],
) -> dict[str, dict[int, int]]:
    """Return a defensive mutable copy for model-atom readers."""

    return {
        element: {int(charge): int(number) for charge, number in stages.items()}
        for element, stages in counts.items()
    }
