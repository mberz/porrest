import numpy as np
import numpy.testing as npt
import pymc as pm
import pytest

from porrest.eqfluid.implementations import (
    johnson_champoux_allard,
    johnson_champoux_allard_lafarge,
)
from porrest.inference.stochastic import (
    likelihood_function_fluid_parameters,
    likelihood_function_rigid_termination,
)

frequencies = np.linspace(100, 5e3, 20)

eq_fluid_parameters = {
    "porosity": 0.95,
    "tortuosity": 1.2,
    "viscous_permeability": 14.3e-10,
    "thermal_permeability": 30e-10,
    "viscous_length": 80e-6,
    "thermal_length": 200e-6,
}


def _eval(x):
    return x.eval() if hasattr(x, "eval") else np.asarray(x)


def _fluid_args(fluid):
    return [
        float(getattr(fluid, a))
        for a in (
            "density",
            "prandtl_number",
            "viscosity",
            "heat_capacity",
            "static_pressure",
        )
    ]


def _reference_K_rho(model, fluid):
    omega = 2 * np.pi * frequencies
    p = eq_fluid_parameters
    if model == "JCA":
        return johnson_champoux_allard(
            omega,
            p["porosity"],
            p["tortuosity"],
            p["viscous_permeability"],
            p["viscous_length"],
            p["thermal_length"],
            *_fluid_args(fluid),
        )
    return johnson_champoux_allard_lafarge(
        omega,
        p["porosity"],
        p["tortuosity"],
        p["viscous_permeability"],
        p["thermal_permeability"],
        p["viscous_length"],
        p["thermal_length"],
        *_fluid_args(fluid),
    )


@pytest.mark.parametrize("model", ["JCA", "JCAL"])
def test_fluid_parameters(model, standard_air):
    out = likelihood_function_fluid_parameters(
        model,
        eq_fluid_parameters,
        frequencies,
        standard_air,
        context=pm.Model(),
    )
    K, rho = _reference_K_rho(model, standard_air)
    for o, r in zip(out, [K.real, K.imag, rho.real, rho.imag], strict=True):
        npt.assert_allclose(_eval(o), r, rtol=1e-10)


@pytest.mark.parametrize("target", ["absorption", "reflection", "impedance"])
def test_rigid_termination(target, standard_air):
    h = 30e-3
    out = likelihood_function_rigid_termination(
        "JCA",
        eq_fluid_parameters,
        frequencies,
        h,
        standard_air,
        target=target,
        context=pm.Model(),
    )

    K, rho = _reference_K_rho("JCA", standard_air)
    Z, k = np.sqrt(K * rho), 2 * np.pi * frequencies * np.sqrt(rho / K)
    Z_0 = float(standard_air.speed_of_sound) * float(standard_air.density)
    Z_s = -1j * Z / np.tan(k * h)
    R = (Z_s - Z_0) / (Z_s + Z_0)
    ref = {
        "absorption": [1 - np.abs(R) ** 2],
        "reflection": [R.real, R.imag],
        "impedance": [Z_s.real, Z_s.imag],
    }[target]
    out = [out] if target == "absorption" else out
    for o, r in zip(out, ref, strict=True):
        npt.assert_allclose(_eval(o), r, rtol=1e-8)
