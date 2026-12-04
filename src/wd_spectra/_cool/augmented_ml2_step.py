"""Coupled temperature/element-velocity proposal of the dense-helium worker.

The unknowns are the log-temperature corrections and the signed ML2 element
velocities of the interfaces. The square augmented system contains the local
energy equations and the exact ML2 temperature-gradient compatibility, scaled
by `ml2_compatibility_scaling.scaled_compatibility`; no trial bound is
eliminated. The auxiliary convective flux is only a proposal: the outer
solver evaluates the flux from the actual temperature gradient. With
``pseudo_time_step`` the energy rows gain the pseudo-time term used by
`pseudo_time.pseudo_time_initializer`.
"""
import logging
import numpy as np
from scipy.optimize import least_squares
from .ml2_compatibility_scaling import scaled_compatibility
from .radiative_rates import radiative_rates
from wd_spectra.constants import STEFAN_BOLTZMANN
from wd_spectra._ml2_auxiliary import ml2_auxiliary_from_gradient


def augmented_model(evaluation,*,thermal_scaled_compatibility=False,pseudo_time_step=None):
    if pseudo_time_step is not None and (not np.isfinite(pseudo_time_step) or pseudo_time_step<=0):
        raise ValueError('pseudo time step must be positive finite')
    p=evaluation.payload
    target=STEFAN_BOLTZMANN*p['atmosphere'].effective_temperature**4
    n=p['atmosphere'].n_depth
    tr=p['convection_transport']
    a,b,c=(tr[k][1:] for k in ('adiabatic_gradient','ml2_radiative_loss','ml2_flux_coefficient'))
    y0=ml2_auxiliary_from_gradient(p['temperature_gradient'][1:],a,b,c,target)
    ys=np.maximum(1.,abs(y0))
    r=p['radiative_flux_interface']/target
    rj=p['radiative_flux_log_temperature_jacobian']/target
    gradient=p['temperature_gradient'][1:]
    operator=p['interface_gradient_operator'][1:]
    material=p['diagnostic_material_model']
    def model(z):
        dt,y=z[:n],y0+ys*z[n:]
        values,responses=material(dt)
        flux=np.r_[0.,np.maximum(y,0)**3]
        fj=np.zeros((n,n-1));fj[1:]=np.diag(3*np.maximum(y,0)**2*ys)
        exchange,exchange_j,thermal,thermal_j=radiative_rates(p,dt)
        cell=exchange+np.diff(flux)
        scale=thermal+flux[:-1]+flux[1:]
        q=cell/scale
        q_t=exchange_j/scale[:,None]-q[:,None]*thermal_j/scale[:,None]
        q_y=np.diff(fj,axis=0)/scale[:,None]-q[:,None]*(fj[:-1]+fj[1:])/scale[:,None]
        if pseudo_time_step is not None:
            # Frozen positive rates are a local time preconditioner. The
            # bottom stellar-flux boundary is algebraic; all other cells
            # evolve in the sign of their actual net heating.
            frozen=p['cell_energy_scale']/target
            time_j=np.zeros((n-1,n));time_j[np.arange(n-1),np.arange(n-1)]=1/pseudo_time_step
            energy=np.r_[cell/frozen-dt[:-1]/pseudo_time_step,r[-1]+rj[-1]@dt+flux[-1]-1]
            energy_j=np.vstack((np.hstack((exchange_j/frozen[:,None]-time_j,
                np.diff(fj,axis=0)/frozen[:,None])),np.r_[rj[-1],fj[-1]]))
        else:
            energy=r+rj@dt+flux-1
            energy[:-1]-=q
            energy_j=np.hstack((rj,fj));energy_j[:-1]-=np.hstack((q_t,q_y))
        scale_options={}
        if thermal_scaled_compatibility:
            # Adjacent-cell thermal emission gives the local energy
            # resolution required of this interface's physical ML2 flux.
            face_thermal=np.r_[thermal[0],.5*(thermal[:-1]+thermal[1:]),thermal[-1]][1:]
            face_thermal_j=np.vstack((thermal_j[0],.5*(thermal_j[:-1]+thermal_j[1:]),thermal_j[-1]))[1:]
            scale_options=dict(thermal_scale=face_thermal,thermal_scale_jacobian=face_thermal_j)
        compatibility,gj,yj=scaled_compatibility(gradient+operator@dt,y,
            tuple(v[1:] for v in values),tuple(v[1:] for v in responses),operator,target,**scale_options)
        compatibility_j=np.hstack((gj,np.diag(yj*ys)))
        return np.r_[energy,compatibility],np.vstack((energy_j,compatibility_j))
    return model


def augmented_step(state,evaluation,radius,budget,*,thermal_scaled_compatibility=False,
                   pseudo_time_step=None):
    """Bounded least-squares proposal in state coordinates.

    Log-temperature corrections are bounded by ``radius``; the velocities are
    unbounded. Records the proposed velocities in the evaluation payload.
    """
    model=augmented_model(evaluation,thermal_scaled_compatibility=thermal_scaled_compatibility,
                          pseudo_time_step=pseudo_time_step)
    n=len(state); evaluations=0
    cached_x=cached=None
    def values(z):
        nonlocal cached_x,cached,evaluations
        if cached_x is None or not np.array_equal(cached_x,z):
            cached_x=z.copy();cached=model(z);evaluations+=1
            if evaluations % 50 == 0:
                logging.getLogger(__name__).info('Augmented ML2 evaluation %d: energy %.6g compatibility %.3g',
                    evaluations,np.max(abs(cached[0][:n])),np.max(abs(cached[0][n:])))
        return cached
    bounds=(np.r_[np.full(n,-radius),np.full(n-1,-np.inf)],
            np.r_[np.full(n,radius),np.full(n-1,np.inf)])
    result=least_squares(lambda z:values(z)[0],np.zeros(2*n-1),jac=lambda z:values(z)[1],
        bounds=bounds,x_scale=np.r_[np.full(n,radius),np.ones(n-1)],
        max_nfev=budget,ftol=None,xtol=1e-14,gtol=1e-10)
    dt=result.x[:n]
    p=evaluation.payload;tr=p['convection_transport']
    target=STEFAN_BOLTZMANN*p['atmosphere'].effective_temperature**4
    initial_velocity=ml2_auxiliary_from_gradient(p['temperature_gradient'][1:],
        *(tr[k][1:] for k in ('adiabatic_gradient','ml2_radiative_loss','ml2_flux_coefficient')),target)
    p['diagnostic_augmented_proposed_velocity']=(initial_velocity+
        np.maximum(1.,abs(initial_velocity))*result.x[n:])
    print(f'Augmented ML2: {result.nfev} evaluations status={result.status} '
          f'energy={np.max(abs(result.fun[:n])):.6g} compatibility={np.max(abs(result.fun[n:])):.3g} '
          f'max dlnT={np.max(abs(dt)):.6g}',flush=True)
    return np.linalg.solve(evaluation.payload['log_temperature_from_state'],dt)
