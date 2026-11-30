"""Scaled ML2 gradient-velocity compatibility for the augmented proposal.

The compatibility defect relates an interface's temperature gradient to its
signed ML2 element velocity. Its scale must stay meaningful through
convective onset: an initially stable layer must not keep its large
stability-gap tolerance after the auxiliary velocity becomes convective. The
C1 scale below uses the stellar-flux excess on the convective branch, and the
current stable gap on the negative-velocity branch. With ``thermal_scale``,
the local thermal emission, bounded by the stellar flux, sets the velocity
floor instead. No physical equation is replaced.
"""
import numpy as np
from wd_spectra._ml2_auxiliary import ml2_auxiliary_compatibility,ml2_scaled_coefficients


def scaled_compatibility(gradient,y,coefficients,responses,operator,target,*,
                         thermal_scale=None,thermal_scale_jacobian=None):
    defect,tangent,y_tangent=ml2_auxiliary_compatibility(
        gradient,y,coefficients,responses,operator,target)
    ad,loss,coefficient=coefficients
    a,b=ml2_scaled_coefficients(loss,coefficient,target)
    negative=np.minimum(y,0.)
    if thermal_scale is None:
        velocity=np.ones_like(y)
        velocity_y=np.zeros_like(y)
        velocity_j=None
    else:
        thermal=np.asarray(thermal_scale)
        if thermal.shape!=y.shape or np.any(thermal<=0) or np.any(~np.isfinite(thermal)):
            raise ValueError('local compatibility scale requires positive finite interface emission')
        # Smoothly restrict the emission scale by Fstar: both local energy
        # and absolute stellar-flux conservation must remain meaningful.
        thermal=thermal/(1+thermal)
        positive=np.maximum(y,0.)
        velocity=np.cbrt(thermal+positive**3)
        velocity_y=positive**2/velocity**2
        if responses is not None:
            if thermal_scale_jacobian is None:
                raise ValueError('differentiated thermal norm requires its temperature response')
            velocity_j=(thermal_scale_jacobian/(1+np.asarray(thermal_scale))[:,None]**2
                /(3*velocity[:,None]**2))
    stable=velocity**2+negative**2
    root=np.sqrt(stable)
    scale=a*root+b*stable
    residual=defect/scale
    sy=(a/root+2*b)*(negative+velocity*velocity_y)
    y_j=(y_tangent-residual*sy)/scale
    if responses is None: return residual,None,y_j
    _,loss_j,coefficient_j=responses
    material_velocity=np.cbrt(target/coefficient)
    log_vj=-coefficient_j/(3*coefficient[:,None])
    aj=loss_j*material_velocity[:,None]+a[:,None]*log_vj
    bj=2*b[:,None]*log_vj
    scale_j=aj*root[:,None]+bj*stable[:,None]
    if thermal_scale is not None:
        scale_j+=(a/root+2*b)[:,None]*velocity[:,None]*velocity_j
    return residual,(tangent-residual[:,None]*scale_j)/scale[:,None],y_j
