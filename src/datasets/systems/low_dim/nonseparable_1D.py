import numpy as np
from typing import Dict, Optional, Tuple
from ...base import DynamicalSystem

class NonSeparable1D(DynamicalSystem):

    def __init__(self, energy_range: Tuple[float, float] = (0.6, 3.0)):
        e_min, e_max = energy_range
        if not 0.5 < e_min < e_max:
            raise ValueError("energy_range must satisfy 0.5 < e_min < e_max "
                             "(H >= 1/2 everywhere, with equality only at the origin)")
        super().__init__("NonSeparable-1D", 2, energy_range=tuple(energy_range))

    def dynamics(self, t: float, state: np.ndarray) -> np.ndarray:
        q, p = state
        return np.array([(q ** 2 + 1.0) * p, -q * (p ** 2 + 1.0)])

    def hamiltonian(self, state: np.ndarray) -> float:
        q, p = state
        return 0.5 * (q ** 2 + 1.0) * (p ** 2 + 1.0)

    def generate_initial_conditions(self, n_trajectories: int, seed: Optional[int] = None) -> np.ndarray:
        """Sample states on prescribed energy levels E ~ U(energy_range).

        For each E, q is drawn uniformly in [-q_max, q_max] with q_max = sqrt(2E - 1), and p is
        solved from H = E:  p² = 2E/(q²+1) - 1  (sign chosen at random). No rejection is needed,
        since p² >= 0 exactly on that interval.
        """
        rng = np.random.default_rng(seed)
        e_min, e_max = self.params["energy_range"]
        E = rng.uniform(e_min, e_max, n_trajectories)
        q_max = np.sqrt(2.0 * E - 1.0)
        q = rng.uniform(-1.0, 1.0, n_trajectories) * q_max
        p = np.sqrt(np.maximum(2.0 * E / (q ** 2 + 1.0) - 1.0, 0.0)) \
            * rng.choice([-1.0, 1.0], n_trajectories)
        return np.column_stack([q, p])

    def get_plot_config(self) -> Dict:
        r = float(np.sqrt(2.0 * self.params["energy_range"][1] - 1.0)) * 1.1
        return {
            "state_labels": [r"$q$", r"$p$"],
            "phase_space": True,
            "x_range": [-r, r],
            "y_range": [-r, r],
        }