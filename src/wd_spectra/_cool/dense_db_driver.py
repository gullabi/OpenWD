"""Entry point of the dense-helium DB worker: one atmosphere, spectrum and record.

``python -m wd_spectra._cool.dense_db_driver TEFF --logg LOGG --output-root DIR
--interaction-table TABLE --dense-heminus-ff TABLE`` (normally started by
`run_cool_db`) solves one atmosphere into ``DIR/TEFF``. Around the worker
(`dense_helium_eos.solve`) it installs:

- a structure continuum quadrature extended from 10 micron to 10^8 Angstrom
  at the existing log spacing. The usual interval captures nearly all of the
  bolometric flux, but not the opacity-weighted heating and cooling of the
  cool, transparent upper layers. Line grids, opacity callbacks, physics and
  convergence gates are unchanged;
- 8-angle column-mass transfer in the structure and in the fixed-atmosphere
  synthesis, with the direct coupled spectrum of `dense_direct_spectrum`;
- up to 80 pseudo-time sweeps before the first static solve
  (`pseudo_time`), with telemetry in ``DIR/pseudo-time-TEFF.jsonl``;
- provenance metadata of these choices in the atmosphere.
"""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
from wd_spectra import atmosphere

THERMAL_MAXIMUM_WAVELENGTH = 1e8
STRUCTURE_ANGLES = 8
PSEUDO_TIME_SWEEPS = 80


def extend_grid(grid,maximum):
    """Append nodes up to ``maximum`` at the grid's last log spacing."""
    grid=np.asarray(grid)
    if maximum<=grid[-1]: raise ValueError('thermal extension must exceed the existing upper wavelength')
    step=np.log(grid[-1]/grid[-2])
    count=int(np.ceil(np.log(maximum/grid[-1])/step))
    tail=np.geomspace(grid[-1],maximum,count+1)[1:]
    return np.r_[grid,tail]


class StructureNumpy:
    """numpy for wd_spectra.atmosphere, with the structure continuum grid extended.

    The helium structure solver builds its continuum grid as
    ``np.geomspace(100., 100_000., n)``; only that call is extended.
    """

    def __init__(self,original,maximum):
        self.original,self.maximum=original,maximum
    def __getattr__(self,name):return getattr(self.original,name)
    def geomspace(self,start,stop,num=50,*args,**kwargs):
        grid=self.original.geomspace(start,stop,num,*args,**kwargs)
        if start==100. and stop==100000.:
            extended=extend_grid(grid,self.maximum)
            print(f'EXTENDED THERMAL QUADRATURE: {len(grid)} -> {len(extended)} continuum nodes; '
                  f'upper wavelength {self.maximum:g} A; original nodes unchanged',flush=True)
            return extended
        return grid


@contextmanager
def extended_quadrature(maximum):
    with patch.object(atmosphere,'np',StructureNumpy(atmosphere.np,maximum)):
        yield


def parse_arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('temperature',type=int)
    parser.add_argument('--logg',type=float,default=8.,help='log10 surface gravity in cgs')
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--interaction-table',type=Path,required=True,
        help='HNC interaction table of the dense-helium EOS')
    parser.add_argument('--dense-heminus-ff',type=Path,required=True,
        help='dense-fluid He- free-free factor table (Rogers-Young S(k))')
    return parser.parse_args(argv)


def run(args):
    from wd_spectra import adaptive_structure as adaptive
    from . import dense_db_runner as runner
    from .dense_direct_spectrum import direct_result
    from .dense_helium_eos import solve
    from .pseudo_time import pseudo_time_initializer
    original=adaptive.solve_adaptive_lte_structure
    def record(seed,wave,**options):
        if wave[-1]!=THERMAL_MAXIMUM_WAVELENGTH:
            raise ValueError('structure wavelength extension was not applied')
        options['metadata']={**options.get('metadata',{}),
            'thermal_wavelength_maximum_angstrom':float(wave[-1]),
            'thermal_wavelength_count':len(wave),
            'structure_n_angle':options['n_angle'],
            'pseudo_time_initializer_sweeps':PSEUDO_TIME_SWEEPS,
            'pseudo_time_nonlinear_convection':True,
            'pseudo_time_handoff_on_local_balance':True,
            'pseudo_time_is_physical_evolution':False,
            'pseudo_time_is_static_convergence':False}
        return original(seed,wave,**options)
    original_compute=runner.compute_db
    def direct_compute(*arguments,**options):
        return direct_result(original_compute(*arguments,**options),STRUCTURE_ANGLES)
    with ExitStack() as stack:
        stack.enter_context(pseudo_time_initializer(PSEUDO_TIME_SWEEPS,
            args.output_root/f'pseudo-time-{args.temperature}.jsonl'))
        stack.enter_context(extended_quadrature(THERMAL_MAXIMUM_WAVELENGTH))
        stack.enter_context(patch.object(adaptive,'solve_adaptive_lte_structure',record))
        # The worker already chose its structure and formal-transfer grid.
        # Do not run the public gray-seed selector inside the dense EOS scope
        # when compute_db performs fixed-atmosphere synthesis.
        stack.enter_context(patch.object(runner,'DBConfig',partial(runner.DBConfig,
            transfer_discretization='column-mass')))
        stack.enter_context(patch.object(runner,'compute_db',direct_compute))
        stack.enter_context(patch.object(runner,'radiative_equilibrium_helium_atmosphere',
            partial(runner.radiative_equilibrium_helium_atmosphere,n_angle=STRUCTURE_ANGLES,
                transfer_discretization='column-mass')))
        solve(args)


def main(argv=None):
    run(parse_arguments(argv))


if __name__=='__main__':main()
