"""Cool dense-helium DB worker, its physics, and the molecular-DAB data check.

`run_model` runs the ``"dense-db"`` workflow in a separate process with
`run_cool_db`: `dense_db_driver` solves one atmosphere with the dense-helium
EOS and opacity of `dense_helium_eos` installed over the public DB solver
(`dense_helium_scope`), and `audit_dense_spectrum` checks it independently.
The remaining modules supply that worker's physics (HNC fluid, He2+ potential
and bound states, trace-ion chemistry, REOS.3 interpolation) and its solver
pieces (transport seeds, pseudo-time initializer, nonlinear ML2 proposals,
column-mass transfer, measured-step guard). `molecular_dab_data` checks the
external H2-He CIA table of molecular DAB models. `compute_db` also uses
`inverse_ml2_step` for its ML2 onset proposal, and the DQ dense-helium host
uses `dense_helium_fluid`.
"""
