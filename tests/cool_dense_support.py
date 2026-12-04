"""Shared fixtures of the tests/test_cool_*.py tests of wd_spectra._cool.

`nonlinear_convection_model` is a reference nonlinear-ML2 trial model. The
dense-helium worker does not use it: the augmented and inverse proposal tests
compare their energy rows with this independent construction.
`trial_evaluation` and `energy_evaluation` are synthetic solver evaluations;
`Column` and `AnalyticBulk` are minimal atmosphere and bulk-EOS doubles.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from wd_spectra.constants import BOLTZMANN, HELIUM_MASS, STEFAN_BOLTZMANN
from wd_spectra.convection import _ml2_contrast_and_root, _ml2_flux_coefficient_response
from wd_spectra._cool.radiative_rates import radiative_rates


@dataclass
class Column:
    temperature: np.ndarray
    gas_pressure: np.ndarray
    rosseland_optical_depth: np.ndarray
    mass_density: np.ndarray
    gravity: float = 1e8
    effective_temperature: float = 5000.

    @property
    def n_depth(self): return len(self.temperature)

    @property
    def logg(self): return float(np.log10(self.gravity))


class AnalyticBulk:
    """Ideal-gas bulk EOS double; never substituted for REOS in an atmosphere."""

    def evaluate(self, p, t):
        p, t = np.broadcast_arrays(p, t)
        return p*HELIUM_MASS/(BOLTZMANN*t), 1.5*BOLTZMANN*t/HELIUM_MASS, p < 1e15

    def thermodynamics(self, t, p):
        from wd_spectra.eos import HeliumThermodynamics
        t, p = np.broadcast_arrays(np.asarray(t, float), np.asarray(p, float))
        return HeliumThermodynamics(np.full_like(t, 2.5*BOLTZMANN/HELIUM_MASS),
                                    np.ones_like(t), np.full_like(t, .4))


def trial_evaluation():
    """Both stable and convecting interfaces, with nonzero material response."""
    n = 4
    target = STEFAN_BOLTZMANN * 8000.**4
    loss = np.array([.1, .3, .03, .002])
    coefficient = target * np.array([1., 3., 20., 100.])
    gradient = np.array([.6, .2, .5, .45])
    adiabatic = np.full(n, .4)
    operator = np.array([[1., 0., 0., 0.], [-1., 1., 0., 0.],
                         [0., -1., 1., 0.], [0., 0., -1., 1.]])
    response = (np.eye(n)*.03, loss[:, None]*np.eye(n)*.2,
                coefficient[:, None]*np.eye(n)*-.7)
    excess = np.maximum(gradient-adiabatic, 0.)
    contrast = excess / (np.sqrt(.25*loss**2+excess)+.5*loss)
    convective = coefficient*contrast**3
    convective[0] = 0.
    radiation = target*np.array([.95, .9, .5, .6])
    payload = dict(atmosphere=SimpleNamespace(effective_temperature=8000.),
                   radiative_flux_interface=radiation,
                   radiative_flux_log_temperature_jacobian=target*np.eye(n)*.4,
                   temperature_gradient=gradient, interface_gradient_operator=operator,
                   convection_transport=dict(adiabatic_gradient=adiabatic,
                       ml2_radiative_loss=loss, ml2_flux_coefficient=coefficient),
                   ml2_coefficient_log_temperature_responses=response,
                   log_temperature_from_state=np.linalg.inv(operator))
    return SimpleNamespace(payload=payload, residual=(radiation+convective)/target-1.)


def energy_evaluation(exact=False):
    """`trial_evaluation` with local-energy rows; ``exact`` adds a material model."""
    ev=trial_evaluation(); p=ev.payload
    p['atmosphere'].n_depth=4
    target=STEFAN_BOLTZMANN*8000**4
    p['radiative_cell_energy_defect']=np.diff(p['radiative_flux_interface'])
    p['radiative_cell_energy_log_temperature_jacobian']=np.diff(p['radiative_flux_log_temperature_jacobian'],axis=0)
    p['thermal_cell_emission']=target*np.array([.1,.3,20.])
    p['thermal_cell_emission_log_temperature_jacobian']=p['thermal_cell_emission'][:,None]*np.eye(3,4)*.7
    if exact:
        tr=p['convection_transport']
        a,b,c=(tr[k] for k in ('adiabatic_gradient','ml2_radiative_loss','ml2_flux_coefficient'))
        aj,bj,cj=p['ml2_coefficient_log_temperature_responses']
        def material(dt):
            coef=(a+aj@dt+.2*dt**2,b*np.exp((bj/b[:,None])@dt),c*np.exp((cj/c[:,None])@dt))
            jac=(aj+np.diag(.4*dt),coef[1][:,None]*(bj/b[:,None]),coef[2][:,None]*(cj/c[:,None]))
            return coef,jac
        p['diagnostic_material_model']=material
    return ev


def nonlinear_convection_model(evaluation, cell_scale=None, *, direct_energy=False,
                                current_energy=False):
    """Cheap trial model: tangent radiation/materials, nonlinear local ML2.

    Its residual is a proposal model only. Every outer trial still rebuilds
    actual thermodynamics, opacity, radiation and convection.
    """
    payload = evaluation.payload
    target = STEFAN_BOLTZMANN * payload["atmosphere"].effective_temperature**4
    radiation = payload["radiative_flux_interface"] / target
    radiation_jacobian = payload["radiative_flux_log_temperature_jacobian"] / target
    gradient = payload["temperature_gradient"]
    gradient_operator = payload["interface_gradient_operator"]
    transport = payload["convection_transport"]
    ad, loss, coefficient = (transport[k] for k in
                             ("adiabatic_gradient", "ml2_radiative_loss", "ml2_flux_coefficient"))
    ad_response, loss_response, coefficient_response = payload["ml2_coefficient_log_temperature_responses"]
    log_loss_response = loss_response / loss[:, None]
    log_coefficient_response = coefficient_response / coefficient[:, None]
    if cell_scale is not None:
        cell_radiation_jacobian = (
            payload["radiative_cell_energy_log_temperature_jacobian"]/target
            if direct_energy else np.diff(radiation_jacobian, axis=0))
        if current_energy:
            if not direct_energy:
                raise ValueError("Current energy normalization requires direct energy derivatives")
            emission = payload["thermal_cell_emission"]/target
            log_emission_response = (payload["thermal_cell_emission_log_temperature_jacobian"]
                                     / payload["thermal_cell_emission"][:, None])
    def model(delta):
        g = gradient + gradient_operator @ delta
        if 'diagnostic_material_model' in payload:
            (a,b,c), responses = payload['diagnostic_material_model'](delta)
        else:
            a = ad + ad_response @ delta
            b = loss * np.exp(log_loss_response @ delta)
            c = coefficient * np.exp(log_coefficient_response @ delta)
            responses = (ad_response, b[:, None]*log_loss_response, c[:, None]*log_coefficient_response)
        excess = np.maximum(g-a, 0.)
        contrast, root = _ml2_contrast_and_root(excess, b)
        flux = c*contrast**3
        derivative = 3*c*contrast**2/np.maximum(2*root, np.finfo(float).tiny)
        material_jacobian = _ml2_flux_coefficient_response(
            g, (a, b, c), responses)
        convection_jacobian = derivative[:, None]*gradient_operator + material_jacobian
        flux[0] = 0.
        convection_jacobian[0] = 0.
        residual = radiation + radiation_jacobian @ delta + flux/target - 1
        tangent = radiation_jacobian + convection_jacobian/target
        if cell_scale is not None:
            # Use the directly evaluated absorption*(J-B) term at the base
            # state, avoiding subtraction of nearly equal surface fluxes.
            radiative_cell = payload["radiative_cell_energy_defect"]/target
            cell_defect = (radiative_cell + cell_radiation_jacobian@delta
                           + np.diff(flux)/target)
            cell_radiation_response = cell_radiation_jacobian
            normalization = cell_scale
            if direct_energy and payload.get('diagnostic_positive_radiative_rates',False):
                exchange,cell_radiation_response,_,_=radiative_rates(payload,delta)
                cell_defect=exchange+np.diff(flux)/target
            if current_energy:
                exchange,cell_radiation_response,thermal,thermal_response=radiative_rates(payload,delta)
                cell_defect=exchange+np.diff(flux)/target
                normalization = thermal + (flux[:-1]+flux[1:])/target
                normalization_response = (thermal_response
                    + (convection_jacobian[:-1]+convection_jacobian[1:])/target)
            normalized_defect = cell_defect/normalization
            residual[:-1] -= normalized_defect
            tangent[:-1] -= (cell_radiation_response
                            + np.diff(convection_jacobian, axis=0)/target) / normalization[:, None]
            if current_energy:
                tangent[:-1] += normalized_defect[:, None]*normalization_response/normalization[:, None]
        return residual, tangent
    return model
