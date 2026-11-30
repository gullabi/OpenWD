"""Classical (trace-carbon, helium-dominated) DQ model; private implementation.

Public callers use :mod:`wd_spectra.models.dq`, which runs :mod:`.worker` in
an isolated interpreter. Importing OpenWD does not import this package.

Modules:

- :mod:`.runtime`: assembles the released material and runs one cold start.
- :mod:`.base`: chemistry, EOS, cold seed and the call into the shared
  structure solver.
- :mod:`.opacity`: He, carbon and C2 opacity shared by structure and spectrum.
- :mod:`.refractive_material`: refractive transfer, Rosseland mean and ML2
  callbacks; :mod:`.refractive_transfer`, :mod:`.refractive_rays` and
  :mod:`.refractive_response` are its transfer kernels.
- :mod:`.swan_lines`: C2 Swan bands from a line list.
- :mod:`.structure_grid`: structure wavelength grids.
- :mod:`.validation`: the independent spectrum gate; :mod:`.data` and
  :mod:`.provenance`: checksum-pinned data and source identities.
"""
