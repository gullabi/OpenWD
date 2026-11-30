"""Augmented temperature/velocity proposal of the dense-helium worker."""
import numpy as np
import pytest
from wd_spectra._cool.augmented_ml2_step import augmented_model,augmented_step
from cool_dense_support import energy_evaluation, nonlinear_convection_model


@pytest.mark.parametrize('positive',[False,True])
@pytest.mark.parametrize('thermal_scale',[False,True])
def test_augmented_energy_and_compatibility_tangent(positive,thermal_scale):
    ev=energy_evaluation(True)
    # Ensure a physically positive heating rate for this synthetic column.
    ev.payload['thermal_cell_emission']*=10
    ev.payload['thermal_cell_emission_log_temperature_jacobian']*=10
    ev.payload['diagnostic_positive_radiative_rates']=positive
    model=augmented_model(ev,thermal_scaled_compatibility=thermal_scale)
    direct=nonlinear_convection_model(ev,np.ones(3),direct_energy=True,current_energy=True)
    np.testing.assert_allclose(model(np.zeros(7))[0][:4],direct(np.zeros(4))[0],atol=1e-14)
    np.testing.assert_allclose(model(np.zeros(7))[0][4:],0.,atol=1e-14)
    z=np.array([.01,-.02,.03,-.01,.1,-.03,.02])
    h=1e-6
    fd=np.column_stack([(model(z+h*d)[0]-model(z-h*d)[0])/(2*h) for d in np.eye(7)])
    np.testing.assert_allclose(model(z)[1],fd,rtol=1e-7,atol=1e-9)


def test_coupled_step_temperature_bound():
    ev=energy_evaluation(True)
    step=augmented_step(np.zeros(4),ev,.04,300)
    dt=ev.payload['log_temperature_from_state']@step
    assert np.max(abs(dt)) <= .04*(1+1e-12)
    direct=nonlinear_convection_model(ev,np.ones(3),direct_energy=True,current_energy=True)
    assert np.linalg.norm(direct(dt)[0]) < np.linalg.norm(direct(np.zeros(4))[0])
    assert ev.payload['diagnostic_augmented_proposed_velocity'].shape == (3,)


@pytest.mark.parametrize('time_step',[.01,1.,100.])
def test_augmented_pseudo_time_tangent(time_step):
    ev=energy_evaluation(True)
    ev.payload['thermal_cell_emission']*=10
    ev.payload['thermal_cell_emission_log_temperature_jacobian']*=10
    ev.payload['diagnostic_positive_radiative_rates']=True
    ev.payload['cell_energy_scale']=ev.payload['thermal_cell_emission'].copy()
    model=augmented_model(ev,thermal_scaled_compatibility=True,pseudo_time_step=time_step)
    z=np.array([.01,-.02,.03,-.01,.1,-.03,.02]);h=1e-6
    fd=np.column_stack([(model(z+h*d)[0]-model(z-h*d)[0])/(2*h) for d in np.eye(7)])
    np.testing.assert_allclose(model(z)[1],fd,rtol=1e-7,atol=1e-9)
