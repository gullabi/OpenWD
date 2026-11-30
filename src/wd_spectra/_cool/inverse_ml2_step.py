"""Cheap ML2 energy model with the gradient compatibility eliminated.

`inverse_model` is the proposal model of `compute_db`'s ML2 onset proposal
(`wd_spectra._ml2_onset_proposal`). Its unknowns are the surface
log-temperature correction and the signed ML2 element velocities; transfer
and material coefficients are linearized at the anchor, and the ML2
gradient-velocity compatibility is solved, not substituted for physical
energy. Outer evaluations still recompute the actual atmospheric flux from T.
"""
import numpy as np
from wd_spectra._ml2_auxiliary import ml2_auxiliary_from_gradient, ml2_auxiliary_compatibility
from wd_spectra.constants import STEFAN_BOLTZMANN
from .radiative_rates import radiative_rates


def inverse_model(evaluation):
    p=evaluation.payload
    target=STEFAN_BOLTZMANN*p['atmosphere'].effective_temperature**4
    n=p['atmosphere'].n_depth
    gradient=p['temperature_gradient'][1:]
    operator=p['interface_gradient_operator'][1:]
    transport=p['convection_transport']
    ad,loss,coeff=(transport[k][1:] for k in
        ('adiabatic_gradient','ml2_radiative_loss','ml2_flux_coefficient'))
    ad_j,loss_j,coeff_j=(v[1:] for v in p['ml2_coefficient_log_temperature_responses'])
    loss_log_j=loss_j/loss[:,None]; coeff_log_j=coeff_j/coeff[:,None]
    y0=ml2_auxiliary_from_gradient(gradient,ad,loss,coeff,target)
    yscale=np.maximum(1.,abs(y0))
    radiation=p['radiative_flux_interface']/target
    radiation_j=p['radiative_flux_log_temperature_jacobian']/target
    cell=p['radiative_cell_energy_defect']/target
    cell_j=p['radiative_cell_energy_log_temperature_jacobian']/target
    emission=p['thermal_cell_emission']/target
    emission_log_j=p['thermal_cell_emission_log_temperature_jacobian']/p['thermal_cell_emission'][:,None]

    def model(z):
        y=y0+yscale*z[1:]
        dt=np.full(n,z[0])
        for _ in range(20):
            a=ad+ad_j@dt
            b=loss*np.exp(loss_log_j@dt)
            c=coeff*np.exp(coeff_log_j@dt)
            responses=(ad_j,b[:,None]*loss_log_j,c[:,None]*coeff_log_j)
            defect,tangent,dy=ml2_auxiliary_compatibility(gradient+operator@dt,y,
                (a,b,c),responses,operator,target)
            equations=np.concatenate(([dt[0]-z[0]],defect))
            matrix=np.vstack((np.eye(n)[0],tangent))
            if np.max(abs(equations))<1e-13: break
            dt-=np.linalg.solve(matrix,equations)
        else:
            raise RuntimeError('Inner ML2 compatibility did not solve; no replacement state used')
        rhs=np.zeros((n,n)); rhs[0,0]=1
        rhs[1:,1:]=np.diag(-dy*yscale)
        dt_j=np.linalg.solve(matrix,rhs)
        flux=np.concatenate(([0.],np.maximum(y,0.)**3))
        flux_j=np.zeros((n,n)); flux_j[1:,1:]=np.diag(3*np.maximum(y,0.)**2*yscale)
        exchange,exchange_j,thermal,thermal_j=radiative_rates(p,dt)
        thermal_j=thermal_j@dt_j
        energy=exchange+np.diff(flux)
        energy_j=exchange_j@dt_j+np.diff(flux_j,axis=0)
        scale=thermal+flux[:-1]+flux[1:]
        scale_j=thermal_j+flux_j[:-1]+flux_j[1:]
        residual=radiation+radiation_j@dt+flux-1
        jacobian=radiation_j@dt_j+flux_j
        residual[:-1]-=energy/scale
        jacobian[:-1]-=energy_j/scale[:,None]-(energy/scale**2)[:,None]*scale_j
        return residual,jacobian,dt,dt_j
    return model
