"""DQ opacity: helium continuum and lines, carbon lines and C2 bands.

One opacity serves both the structure iterations and the final spectrum. It
is assembled in four material layers, each a subclass of the previous one:

``DQOpacityMaterial``
    Evaluates the opacity one depth column at a time through an exact
    per-layer cache (:mod:`.dq_exact_opacity_cache`): He continuum with the
    dense-helium He- free-free correction, He I/He II lines, carbon
    bound-free and line opacity, and C2. The C2 systems other than Swan come
    from the binned ExoMol table (:mod:`wd_spectra.c2_profiles`), the Swan
    bands from a line list, and the C-A bands from their packaged table when
    included. All E1 C I-IV lines with f >= 1e-4 are declared. The structure grid adds an opacity-sampling grid
    at resolving power ``sampling_r`` over 3800-6800 A (MARCS samples line
    opacity in the same way; Gustafsson et al. 2008, A&A 486, 951).
``ScreenedHeliumLinesMaterial``
    Omits He I line/layer pairs whose proven opacity bound is below 1e-10 of
    the continuum (:mod:`.dq_bounded_helium_lines`).
``CellAveragedSwanMaterial``
    Evaluates each Swan line, with its thermal Doppler profile, averaged over
    the density-shift interval of its depth cell (Blouin & Dufour 2019 shift
    of 0.2 rho eV between the cell faces; :mod:`.swan_lines`).
``ScreenedCarbonLinesMaterial``
    Omits carbon line/layer pairs below the same 1e-10 bound and decides the
    UV resonance-wing support on the complete atmosphere
    (:mod:`.dq_bounded_carbon_lines`).
"""
from dataclasses import replace
import json
import time

import numpy as np

from . import base as dq
from .continuum_batches import helium_continuum_absorption
from .data import data_root
from .dq_bounded_carbon_lines import BoundedCarbonLines
from .dq_bounded_helium_lines import bounded_helium_lines
from .dq_exact_opacity_cache import ExactLayerOpacityCache, subset
from .structure_grid import sampling_grid
from .swan_lines import CachedSwanLines
from wd_spectra.c2_profiles import C2RotationalProfiles, swan_density_shift_wavenumber
from wd_spectra.helium import (
    helium_i_resonance_line_mass_absorption_coefficient,
    helium_ii_line_mass_absorption_coefficient,
)
from wd_spectra.metals import metal_bound_free_mass_absorption_coefficient


def atomic_keys_and_anchors(database, threshold=1e-4):
    selected=[(ion,line) for ion in database.ion_stages('C') for line in ion.transitions
        if line.transition_type=='E1' and line.absorption_oscillator_strength>=threshold]
    if not selected:
        raise ValueError('No declared carbon lines')
    centers=np.array([line.wavelength_vacuum_angstrom for ion,line in selected])
    if np.any(~np.isfinite(centers)) or np.any(centers<=0):
        raise ValueError('Invalid atomic line center')
    return tuple(('C',ion.charge,line.lower_index,line.upper_index) for ion,line in selected),\
        (min(100.,float(centers.min())),max(100000.,float(centers.max())))


def pressure_faces(pressure):
    p=np.asarray(pressure,dtype=float)
    if p.ndim!=1 or len(p)<2 or np.any(~np.isfinite(p)) or np.any(p<=0) or np.any(np.diff(p)<=0):
        raise ValueError('Ordered positive pressures are required')
    middle=.5*(p[1:]+p[:-1])
    # Do not extrapolate the constitutive tables beyond the solved domain.
    # Outer unresolved tails retain the boundary-state convention.
    return np.r_[p[0],middle],np.r_[middle,p[-1]]


class DQOpacityMaterial(dq.DQMaterial):
    """Layer-by-layer DQ opacity, shared by the structure and the synthesis.

    Subclasses supply ``helium_line_opacity``, ``swan_column`` and
    ``carbon_line_opacity``.
    """

    deadline=None

    def check_budget(self):
        if self.deadline is not None and time.monotonic()>=self.deadline:
            raise TimeoutError('DQ wall-time budget exhausted; last diagnostic state retained, no fallback')

    def __init__(self,config,data,table,*,sampling_r=30000.,sampling_phase=.5):
        super().__init__(config,data,table)
        # C2 systems other than Swan: total minus Swan of the tabulated
        # cross sections (see C2RotationalProfiles); Swan comes from the
        # line list in swan_column.
        self.c2_profiles=C2RotationalProfiles(table)
        self.c2_swan_profiles=C2RotationalProfiles(table,component='swan')
        self.atomic_keys,self.atomic_anchors=atomic_keys_and_anchors(self.atomic)
        self.sampling_r,self.sampling_phase=sampling_r,sampling_phase
        self.saved_structure_grid=None
        self.opacity_cache=ExactLayerOpacityCache()
        self.opacity_calls=0
        self.last_opacity_progress=time.monotonic()
        self.ca_table=None

    def absorption(self,current,wavelength):
        self.check_budget()
        # The same opacity path serves the structure and the synthesis.
        if len(wavelength)==1:
            value=float(wavelength[0])
            padded=np.array([value,np.nextafter(value,np.inf)])
            return self.absorption(current,padded)[:1]
        a,carbon,c2=self.chemistry(current)
        self.prepare_opacity_state(a,carbon,c2)
        self.opacity_calls+=1
        value=self.opacity_cache.evaluate(a,carbon,c2,wavelength,self._absorption_from_chemistry)
        if len(wavelength)>10000 and time.monotonic()-self.last_opacity_progress>30:
            print(json.dumps(dict(opacity_calls=self.opacity_calls,
                evaluated_columns=self.opacity_cache.evaluated_columns,
                reused_columns=self.opacity_cache.reused_columns)),flush=True)
            self.last_opacity_progress=time.monotonic()
        return value

    def prepare_opacity_state(self,a,carbon,c2):
        """Hook for state that depends on the complete atmosphere."""

    def _absorption_from_chemistry(self,a,carbon,c2,wavelength):
        dense=self.dense_continuum.correction(wavelength,a.temperature,a.helium_lte_state.neutral_he_density)
        opacity=helium_continuum_absorption(a,wavelength,dense)
        opacity+=self.helium_line_opacity(a,wavelength,opacity)
        opacity+=helium_i_resonance_line_mass_absorption_coefficient(a,wavelength)
        opacity+=helium_ii_line_mass_absorption_coefficient(a,wavelength,stark_table=self.he_ii)
        opacity+=metal_bound_free_mass_absorption_coefficient(a,wavelength,self.atomic,carbon,self.photo)
        opacity+=self.carbon_line_opacity(a,carbon,wavelength,opacity)
        c2_cross_section=np.maximum(self.c2_profiles.cross_section(wavelength,a.temperature)
            -self.c2_swan_profiles.cross_section(wavelength,a.temperature),0.)
        for j in range(a.n_depth):
            c2_cross_section[:,j]+=self.swan_column(a,j,wavelength)
        if self.ca_table is not None:
            c2_cross_section+=self.ca_table.cross_section_for_wavelength_temperature(wavelength,a.temperature)
        opacity+=c2_cross_section*(c2/a.mass_density)[None,:]
        return opacity

    def continuum_absorption(self,current,wavelength):
        """He continuum (with pseudo-continuum) and carbon bound-free: no lines or C2."""
        a,carbon,_=self.chemistry(current)
        dense=self.dense_continuum.correction(wavelength,a.temperature,a.helium_lte_state.neutral_he_density)
        opacity=helium_continuum_absorption(a,wavelength,dense)
        opacity+=metal_bound_free_mass_absorption_coefficient(a,wavelength,self.atomic,carbon,self.photo)
        return opacity

    def structure_grid(self,seed,n_continuum):
        original=super().structure_grid(seed,n_continuum)
        optical=sampling_grid(3800.,6800.,self.sampling_r,self.sampling_phase)
        wave=np.unique(np.r_[original,optical])
        self.saved_structure_grid=wave
        print(f'DQ opacity: {len(self.atomic_keys)} atomic lines, {len(wave)} wavelengths',flush=True)
        return wave


class ScreenedHeliumLinesMaterial(DQOpacityMaterial):
    def helium_line_opacity(self,a,wavelength,background):
        return bounded_helium_lines(a,wavelength,self.he_i,background)[0]


class CellAveragedSwanMaterial(ScreenedHeliumLinesMaterial):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Hornkohl/Parigger Swan lines completed with ExoMol 8states outside
        # their per-band coverage (tools/build_dq_swan_completed.py).
        self.swan_lines=CachedSwanLines(self.table,branches=data_root()/'swan-completed.npz',
            cache_grids=192,strength_cache_bytes=1024**3)
        self.cell_pressure_grid=None
        self.cell_shifts={}

    def prepare_opacity_state(self,a,carbon,c2):
        # Temperature and molecular abundance are constant within each
        # cell; the pressure varies hydrostatically between mass-midpoint
        # faces, and the same coupled REOS/He/C chemistry gives the two face
        # densities and so the Swan shift interval of the cell.
        p=a.gas_pressure
        if self.cell_pressure_grid is None or not np.array_equal(p,self.cell_pressure_grid):
            # A remesh changes numerical cell geometry even at retained nodes.
            self.opacity_cache=ExactLayerOpacityCache()
            self.cell_pressure_grid=p.copy()
        left,right=pressure_faces(p)
        indices=np.repeat(np.arange(a.n_depth),2)
        face=subset(a,indices,a.n_depth)
        face=replace(face,gas_pressure=np.column_stack((left,right)).ravel())
        saved=self.cached
        state=self.chemistry(face)[0]
        self.cached=saved
        shifts=swan_density_shift_wavenumber(state.mass_density).reshape(-1,2)
        self.cell_shifts={float(pj):tuple(s) for pj,s in zip(p,shifts)}

    def swan_column(self,a,j,wavelength):
        left,right=self.cell_shifts[float(a.gas_pressure[j])]
        return self.swan_lines.cell_average(wavelength,float(a.temperature[j]),left,right)


class ScreenedCarbonLinesMaterial(CellAveragedSwanMaterial):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.bounded_carbon=BoundedCarbonLines(self.atomic,self.atomic_keys,self.atomic_anchors)

    def prepare_opacity_state(self,a,carbon,c2):
        super().prepare_opacity_state(a,carbon,c2)
        if self.bounded_carbon.prepare(a,carbon):
            # An unchanged layer can acquire different wings when another
            # layer switches the full-column resonance-support decision.
            self.opacity_cache=ExactLayerOpacityCache()

    def carbon_line_opacity(self,a,carbon,wavelength,background):
        return self.bounded_carbon.evaluate(a,carbon,wavelength,background)[0]
