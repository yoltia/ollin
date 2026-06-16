"""
ollin.systems.nuclear.decay
---------------------------------
Radioactive decay model.

Equation of motion:
    dN/dt = -N / tau

where tau is the mean lifetime of the nucleus.
The half-life is t_{1/2} = tau * ln(2).

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


class RadioactiveDecay(ODESystem):
    """
    Radioactive decay of a population of nuclei.

    Equation of motion:
        dN/dt = -N / tau

    State: u = [N]   (number of nuclei)

    Parameters
    ----------
    tau : float
        Mean lifetime [s].

    Examples
    --------
    >>> decay = RadioactiveDecay(tau=1.0)
    >>> t, u = Solver(Euler()).solve(decay, u0=[100.0], t0=0, tf=5, h=0.05)
    >>> N = u[:, 0]
    >>> N_analytical = 100 * np.exp(-t / decay.tau)
    """

    def __init__(self, tau):
        self.tau = tau

    def __call__(self, u, t):
        N = u[0]
        return [-N / self.tau]

    def analytical(self, t, N0):
        """Analytical solution: N(t) = N0 * exp(-t/tau)."""
        return N0 * np.exp(-t / self.tau)

    @property
    def half_life(self):
        """Half-life: t_{1/2} = tau * ln(2) [s]."""
        return self.tau * np.log(2)

    @property
    def decay_constant(self):
        """Decay constant: lambda = 1/tau [1/s]."""
        return 1.0 / self.tau
