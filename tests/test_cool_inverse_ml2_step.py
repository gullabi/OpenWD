"""compute_db's ML2 onset model eliminates compatibility without changing energy rows."""
import numpy as np
from wd_spectra._cool.inverse_ml2_step import inverse_model
from cool_dense_support import energy_evaluation, nonlinear_convection_model


def test_inverse_eliminates_compatibility_without_changing_energy_equations():
    ev=energy_evaluation()
    inverse=inverse_model(ev)
    direct=nonlinear_convection_model(ev,np.ones(3),direct_energy=True,current_energy=True)
    z=np.array([.01,-.02,.01,-.01])
    r,j,dt,dtj=inverse(z)
    np.testing.assert_allclose(r,direct(dt)[0],rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(j,direct(dt)[1]@dtj,rtol=1e-11,atol=1e-12)
    h=1e-6
    fd=np.column_stack([(inverse(z+h*d)[0]-inverse(z-h*d)[0])/(2*h) for d in np.eye(4)])
    np.testing.assert_allclose(j,fd,rtol=1e-7,atol=1e-9)
