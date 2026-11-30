"""Require column-mass transfer in every structure solve of the dense-helium worker.

Inside `column_mass_transfer`, each call of
`adaptive_structure.solve_adaptive_lte_structure` uses
``transfer_discretization="column-mass"``; a call that asks for a different
discretization raises. No radiation-field functions or cached arrays are
patched.
"""
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch


@contextmanager
def column_mass_transfer():
    from wd_spectra import adaptive_structure as adaptive
    original = adaptive.solve_adaptive_lte_structure

    @wraps(original)
    def solve(*args, **options):
        if options.get("transfer_discretization", "column-mass") != "column-mass":
            raise ValueError("conflicting transfer discretization in the column-mass worker")
        options["transfer_discretization"] = "column-mass"
        return original(*args, **options)

    with patch.object(adaptive, "solve_adaptive_lte_structure", solve):
        yield
