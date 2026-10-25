from functools import partial
from .explicit_extended_space import pihajoki, tao
from .semiexplicit_extended_space import semiexplicit
from .model_field import model_vector_field, rollout
from .symplectic_rk import symplectic_rk

INTEGRATORS = {
    # extended phase space 
    "pihajoki": pihajoki,
    "tao": tao,
    "jayawardana_ohsawa": semiexplicit,                                            # order 2
    "jayawardana_ohsawa4": partial(semiexplicit, order=4, composition="suzuki"),   # order 4
    
    # symplectic implicit RK 
    "midpoint_impl": partial(symplectic_rk, method="midpoint"),                    # order 2
    "gl2": partial(symplectic_rk, method="gl2"),                                   # order 4
    "gl3": partial(symplectic_rk, method="gl3"),                                   # order 6
    "yoshida4_mid": partial(symplectic_rk, method="composed", order=4, composition="triple_jump"),
    "suzuki5_mid": partial(symplectic_rk, method="composed", order=4, composition="suzuki"),
    "yoshida6_mid": partial(symplectic_rk, method="composed", order=6, composition="yoshida"),
}


def get_model_integrator(name):
    if name not in INTEGRATORS:
        raise ValueError(f"Unknown integrator '{name}'. Available: {sorted(INTEGRATORS)}")
    return INTEGRATORS[name]