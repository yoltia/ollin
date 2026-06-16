"""
ollin.systems.mechanics.pendulum
--------------------------------------
Pendulum systems: simple (linear and nonlinear),
damped, and forced.

The pendulum family illustrates inheritance in Ollin:
    SimplePendulum       -- base pendulum, linear approx
    NonlinearPendulum    -- full sin(theta) equation
    DampedPendulum       -- adds dissipation
    ForcedPendulum       -- adds periodic driving

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


class SimplePendulum(ODESystem):
    """
    Simple pendulum in the small-angle (linear) approximation.

    Equation of motion:
        d²theta/dt² = -(g/l) * theta   [linear approx: sin(theta) ≈ theta]

    State: u = [theta, omega]

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²].
    l : float
        Pendulum length [m].
    m : float
        Bob mass [kg].

    Examples
    --------
    >>> system = SimplePendulum(g=9.81, l=1.0, m=1.0)
    >>> t, u = Solver(EulerCromer()).solve(system, u0=[np.pi/18, 0], t0=0, tf=10, h=0.001)
    >>> theta, omega = u[:, 0], u[:, 1]
    """

    def __init__(self, g, l, m):
        self.g = g
        self.l = l
        self.m = m

    def __call__(self, u, t):
        theta, omega = u
        return [omega,
                -(self.g / self.l) * theta]

    def energy(self, u):
        """
        Compute kinetic, potential, and total mechanical energy.

        Parameters
        ----------
        u : np.ndarray, shape (N, 2)
            State array [theta, omega].

        Returns
        -------
        K, U, E : np.ndarray
            Kinetic, potential, and total energy [J].
        """
        theta = u[:, 0]
        omega = u[:, 1]
        K = 0.5 * self.m * (self.l * omega)**2
        U = self.m * self.g * self.l * (1 - np.cos(theta))
        return K, U, K + U

    @property
    def natural_frequency(self):
        """Natural frequency omega_0 = sqrt(g/l) [rad/s]."""
        return np.sqrt(self.g / self.l)

    @property
    def period(self):
        """Small-angle period T = 2*pi/omega_0 [s]."""
        return 2 * np.pi / self.natural_frequency


class NonlinearPendulum(SimplePendulum):
    """
    Simple pendulum with the full nonlinear equation of motion.

    Equation of motion:
        d²theta/dt² = -(g/l) * sin(theta)

    Inherits energy() and period from SimplePendulum.
    Note: period() gives the small-angle approximation;
    the actual period depends on amplitude for large angles.

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²].
    l : float
        Pendulum length [m].
    m : float
        Bob mass [kg].

    Examples
    --------
    >>> system = NonlinearPendulum(g=9.81, l=1.0, m=1.0)
    >>> for theta0_deg in [55, 65, 75, 85]:
    ...     u0 = [np.radians(theta0_deg), 0.0]
    ...     t, u = Solver(EulerCromer()).solve(system, u0=u0, t0=0, tf=10, h=0.001)
    """

    def __call__(self, u, t):
        theta, omega = u
        return [omega,
                -(self.g / self.l) * np.sin(theta)]


class DampedPendulum(NonlinearPendulum):
    """
    Nonlinear pendulum with linear damping.

    Equation of motion:
        d²theta/dt² = -(g/l)*sin(theta) - q*omega

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²].
    l : float
        Pendulum length [m].
    m : float
        Bob mass [kg].
    q : float
        Damping coefficient [1/s].

    Examples
    --------
    >>> for q in [1, 5, 10]:
    ...     system = DampedPendulum(g=9.81, l=1.0, m=1.0, q=q)
    ...     t, u = Solver(EulerCromer()).solve(system, u0=[np.pi/18, 0], t0=0, tf=10, h=0.001)
    """

    def __init__(self, g, l, m, q):
        super().__init__(g, l, m)
        self.q = q

    def __call__(self, u, t):
        theta, omega = u
        return [omega,
                -(self.g / self.l) * np.sin(theta) - self.q * omega]


class ForcedPendulum(DampedPendulum):
    """
    Nonlinear pendulum with damping and periodic driving force.

    Equation of motion:
        d²theta/dt² = -(g/l)*sin(theta) - q*omega + Fd*sin(omega_d*t)

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²].
    l : float
        Pendulum length [m].
    m : float
        Bob mass [kg].
    q : float
        Damping coefficient [1/s].
    Fd : float
        Driving force amplitude [rad/s²].
    omega_d : float
        Driving frequency [rad/s].

    Examples
    --------
    >>> system = ForcedPendulum(g=9.81, l=1.0, m=1.0, q=1.0, Fd=0.2, omega_d=2.0)
    >>> t, u = Solver(EulerCromer()).solve(system, u0=[np.pi/18, 0], t0=0, tf=20, h=0.001)
    """

    def __init__(self, g, l, m, q, Fd, omega_d):
        super().__init__(g, l, m, q)
        self.Fd      = Fd
        self.omega_d = omega_d

    def __call__(self, u, t):
        theta, omega = u
        return [omega,
                -(self.g / self.l) * np.sin(theta)
                - self.q * omega
                + self.Fd * np.sin(self.omega_d * t)]

    def resonance_amplitude(self, omega_0):
        """
        Steady-state amplitude at natural frequency omega_0.

        A(omega_0) = Fd / sqrt((omega_0^2 - omega_d^2)^2 + omega_d^2)

        Parameters
        ----------
        omega_0 : float or array
            Natural frequency [rad/s].
        """
        return self.Fd / np.sqrt(
            (omega_0**2 - self.omega_d**2)**2 + self.omega_d**2)
