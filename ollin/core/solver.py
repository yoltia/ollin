"""
ollin.core.solver
---------------------
The Solver class connects a physical system to a numerical integrator
and produces the time evolution of the state vector.

Design philosophy
-----------------
The solver knows nothing about the physics. It only knows:
    - A system is callable: system(u, t) -> dudt
    - An integrator has an advance method: method.advance(system, u, t, h) -> u_next

This separation means you can combine any system with any integrator
without modifying either. It also means the solver is completely
transparent: it returns raw numpy arrays, giving you full control
over what you do with the results.
"""

import numpy as np


class Solver:
    """
    Numerical solver for physical systems.

    Connects a PhysicalSystem to a numerical integrator and integrates
    the equations of motion over a specified time interval.

    Parameters
    ----------
    method : integrator instance
        An instance of Euler, EulerCromer, RungeKutta4, or any class
        with an advance(system, u, t, h) method.

    Examples
    --------
    >>> from ollin.core.integrators import RungeKutta4
    >>> from ollin.systems.mechanics.pendulum import Pendulum
    >>>
    >>> system = Pendulum(length=1.0, mass=0.5)
    >>> solver = Solver(method=RungeKutta4())
    >>> t, u = solver.solve(system, u0=[0.5, 0.0], t0=0.0, tf=10.0, h=0.01)
    """

    def __init__(self, method):
        self.method = method

    def solve(self, system, u0, t0, tf, h):
        """
        Integrate the system from t0 to tf.

        Parameters
        ----------
        system : PhysicalSystem
            The physical system to integrate.
        u0 : array-like
            Initial state vector at time t0.
        t0 : float
            Initial time.
        tf : float
            Final time.
        h : float
            Time step size.

        Returns
        -------
        t : np.ndarray, shape (N,)
            Array of time values from t0 to tf.
        u : np.ndarray, shape (N, len(u0))
            Array of state vectors. u[i] is the state at time t[i].
            Each column u[:, k] is the time series of the k-th
            component of the state vector.

        Notes
        -----
        Returns raw numpy arrays. Plotting and analysis are left
        entirely to the user, giving full control over the results.

        Examples
        --------
        >>> t, u = solver.solve(pendulum, u0=[0.5, 0.0], t0=0, tf=10, h=0.01)
        >>> theta = u[:, 0]   # angle
        >>> omega = u[:, 1]   # angular velocity
        """
        u0 = np.asarray(u0, dtype=float)
        t  = np.arange(t0, tf, h)
        N  = len(t)
        u  = np.zeros((N, len(u0)))
        u[0] = u0

        for i in range(N - 1):
            u[i+1] = self.method.advance(system, u[i], t[i], h)

        return t, u
