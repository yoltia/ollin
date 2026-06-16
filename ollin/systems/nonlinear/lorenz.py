"""
ollin.systems.nonlinear.lorenz
------------------------------------
The Lorenz system — paradigmatic example of deterministic chaos.

Originally derived by Edward Lorenz (1963) as a simplified model
of atmospheric convection. For classical parameters
(sigma=10, rho=28, beta=8/3) the system exhibits a strange
attractor with sensitive dependence on initial conditions.

    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


class LorenzAttractor(ODESystem):
    """
    The Lorenz system.

    State: u = [x, y, z]

    Parameters
    ----------
    sigma : float
        Prandtl number. Default: 10.0
    rho : float
        Rayleigh number. Default: 28.0
    beta : float
        Geometric factor. Default: 8/3

    Examples
    --------
    >>> lorenz = LorenzAttractor(sigma=10, rho=28, beta=8/3)
    >>> t, u = Solver(RungeKutta4()).solve(lorenz,
    ...                                    u0=[1.0, 1.0, 1.0],
    ...                                    t0=0, tf=50, h=0.001)
    >>> x, y, z = u[:, 0], u[:, 1], u[:, 2]

    Notes
    -----
    Use RungeKutta4 for accurate results. Euler introduces
    significant error for chaotic systems.

    The classical parameters produce the butterfly attractor.
    Varying rho reveals the transition from fixed-point behavior
    (rho < 1) to chaotic behavior (rho > ~24.74).
    """

    def __init__(self, sigma=10.0, rho=28.0, beta=8/3):
        self.sigma = sigma
        self.rho   = rho
        self.beta  = beta

    def __call__(self, u, t):
        x, y, z = u
        dx = self.sigma * (y - x)
        dy = x * (self.rho - z) - y
        dz = x * y - self.beta * z
        return [dx, dy, dz]

    def lyapunov_estimate(self, t, u, eps=1e-8):
        """
        Rough estimate of the largest Lyapunov exponent via
        finite-time separation of two nearby trajectories.

        Parameters
        ----------
        t : np.ndarray
            Time array.
        u : np.ndarray, shape (N, 3)
            Reference trajectory.
        eps : float
            Initial separation magnitude.

        Returns
        -------
        lambda_max : float
            Estimate of the largest Lyapunov exponent [1/s].
        """
        from ollin.core.solver import Solver
        from ollin.core.integrators import RungeKutta4

        u0_perturbed = np.array(u[0]) + eps * np.array([1, 0, 0])
        _, u_pert = Solver(RungeKutta4()).solve(
            self, u0_perturbed, t[0], t[-1], t[1] - t[0])

        separation = np.linalg.norm(u_pert - u, axis=1)
        valid = separation > 0
        if valid.sum() < 2:
            return np.nan

        T = t[-1] - t[0]
        return np.log(separation[valid][-1] / eps) / T
