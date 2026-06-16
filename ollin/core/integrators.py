"""
ollin.core.integrators
--------------------------
Numerical integrators for ordinary differential equations.

Each integrator is an independent class that knows only one thing:
given a system, a current state, and a time step, how to compute
the next state. The integrators have no knowledge of the physics
involved — that knowledge lives entirely in the system object.

Available integrators
---------------------
Euler          : First-order Euler method
EulerCromer    : Euler-Cromer (semi-implicit) method
RungeKutta4    : Classical fourth-order Runge-Kutta method
"""

import numpy as np


class Euler:
    """
    First-order Euler method.

    The simplest numerical integrator. Approximates the derivative
    with a forward finite difference:

        u(t + h) = u(t) + h * f(u(t), t)

    Simple and fast, but accumulates significant error for large
    step sizes. Useful for introducing numerical integration concepts.

    Parameters
    ----------
    None

    Examples
    --------
    >>> method = Euler()
    >>> u_next = method.advance(system, u, t, h)
    """

    def advance(self, system, u, t, h):
        """
        Advance the state by one time step.

        Parameters
        ----------
        system : PhysicalSystem
            The physical system (callable: system(u, t) -> dudt).
        u : array-like
            Current state vector.
        t : float
            Current time.
        h : float
            Time step size.

        Returns
        -------
        u_next : np.ndarray
            State vector at time t + h.
        """
        u = np.asarray(u, dtype=float)
        dudt = np.asarray(system(u, t), dtype=float)
        return u + h * dudt


class EulerCromer:
    """
    Euler-Cromer (semi-implicit) method.

    A modification of the Euler method that updates the velocity
    first and then uses the updated velocity to advance the position.
    Conserves energy much better than plain Euler for oscillatory
    systems, at no additional computational cost.

    For a system [x, v]:
        v(t + h) = v(t) + h * f(x(t), v(t), t)
        x(t + h) = x(t) + h * v(t + h)          <- uses updated v

    Parameters
    ----------
    None
    """

    def advance(self, system, u, t, h):
        """
        Advance the state by one time step using Euler-Cromer.

        Parameters
        ----------
        system : PhysicalSystem
            The physical system.
        u : array-like
            Current state vector. Assumes the second half of u
            contains the velocities (e.g. [x, v] or [theta, omega]).
        t : float
            Current time.
        h : float
            Time step size.

        Returns
        -------
        u_next : np.ndarray
            State vector at time t + h.
        """
        u = np.asarray(u, dtype=float)
        dudt = np.asarray(system(u, t), dtype=float)
        n = len(u)
        u_next = u.copy()
        # Update velocities first (second half of state vector)
        u_next[n//2:] = u[n//2:] + h * dudt[n//2:]
        # Update positions using the updated velocities
        u_next[:n//2] = u[:n//2] + h * u_next[n//2:]
        return u_next


class Verlet:
    """
    Velocity-free Verlet integration algorithm.

    A symplectic integrator especially suited for systems where
    position and velocity are naturally separated (e.g. pendulum,
    molecular dynamics). Uses the recurrence:

        x(t+h) = 2*x(t) - x(t-h) + h² * a(x(t), t)

    For the first step (i=0), falls back to Euler to bootstrap.

    State convention: u = [positions..., velocities...]
    The first half of u are positions, second half are velocities.

    Parameters
    ----------
    None

    Notes
    -----
    Requires access to the previous state, so the Solver stores
    u[i-1] internally when this integrator is used.
    """

    def __init__(self):
        self._u_prev = None

    def advance(self, system, u, t, h):
        """
        Advance the state by one time step using Verlet.

        Parameters
        ----------
        system : PhysicalSystem
            The physical system (callable).
        u : array-like
            Current state [positions, velocities].
        t : float
            Current time.
        h : float
            Time step.

        Returns
        -------
        u_next : np.ndarray
        """
        u    = np.asarray(u, dtype=float)
        n    = len(u)
        k    = n // 2
        dudt = np.asarray(system(u, t), dtype=float)

        if self._u_prev is None:
            # Bootstrap: first step uses Euler
            u_next = u.copy()
            u_next[k:] = u[k:] + h * dudt[k:]
            u_next[:k] = u[:k] + h * u_next[k:]
            self._u_prev = u.copy()
        else:
            u_next = u.copy()
            # Verlet: x(t+h) = 2x(t) - x(t-h) + h²*a(t)
            u_next[:k] = (2*u[:k] - self._u_prev[:k]
                          + dudt[k:] * h**2)
            # Velocity estimate: v = (x(t+h) - x(t-h)) / (2h)
            u_next[k:] = (u_next[:k] - self._u_prev[:k]) / (2*h)
            self._u_prev = u.copy()

        return u_next

    def reset(self):
        """Reset internal state for reuse with a new system."""
        self._u_prev = None


class RungeKutta4:
    """
    Classical fourth-order Runge-Kutta method (RK4).

    The standard workhorse of numerical ODE integration. Achieves
    fourth-order accuracy by evaluating the right-hand side at four
    points within each time step:

        k1 = f(u,          t      )
        k2 = f(u + h/2*k1, t + h/2)
        k3 = f(u + h/2*k2, t + h/2)
        k4 = f(u + h*k3,   t + h  )

        u(t+h) = u(t) + (h/6) * (k1 + 2*k2 + 2*k3 + k4)

    Parameters
    ----------
    None
    """

    def advance(self, system, u, t, h):
        """
        Advance the state by one time step using RK4.

        Parameters
        ----------
        system : PhysicalSystem
            The physical system.
        u : array-like
            Current state vector.
        t : float
            Current time.
        h : float
            Time step size.

        Returns
        -------
        u_next : np.ndarray
            State vector at time t + h.
        """
        u = np.asarray(u, dtype=float)
        k1 = np.asarray(system(u,               t      ), dtype=float)
        k2 = np.asarray(system(u + 0.5*h*k1,    t + 0.5*h), dtype=float)
        k3 = np.asarray(system(u + 0.5*h*k2,    t + 0.5*h), dtype=float)
        k4 = np.asarray(system(u + h*k3,         t + h    ), dtype=float)
        return u + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
