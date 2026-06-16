"""
ollin.systems.mechanics.kinematics
---------------------------------------
Basic kinematic systems: uniform motion, uniformly accelerated
motion, motion with friction, and projectile motion.

Each system follows the Ollin correspondence principle:
    - Physical system   -> class
    - Physical property -> attribute
    - Equation of motion -> __call__ method

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


class UniformMotion(ODESystem):
    """
    Uniform rectilinear motion (MRU).

    Equation of motion:
        dx/dt = v

    State: u = [x]

    Parameters
    ----------
    v : float
        Constant velocity [m/s].

    Examples
    --------
    >>> from ollin.core import Solver, Euler
    >>> system = UniformMotion(v=40.0)
    >>> t, u = Solver(Euler()).solve(system, u0=[0.0], t0=0, tf=4, h=0.01)
    >>> x = u[:, 0]
    """

    def __init__(self, v):
        self.v = v

    def __call__(self, u, t):
        return [self.v]

    def analytical(self, t, x0=0.0):
        """Analytical solution: x(t) = x0 + v*t."""
        return x0 + self.v * t


class UniformlyAcceleratedMotion(ODESystem):
    """
    Uniformly accelerated rectilinear motion (MRUA).

    Equation of motion:
        dv/dt = -g

    State: u = [v]

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²]. Default: 9.81.

    Examples
    --------
    >>> system = UniformlyAcceleratedMotion(g=9.81)
    >>> t, u = Solver(Euler()).solve(system, u0=[0.0], t0=0, tf=10, h=0.1)
    >>> v = u[:, 0]
    """

    def __init__(self, g=9.81):
        self.g = g

    def __call__(self, u, t):
        return [-self.g]

    def analytical(self, t, v0=0.0):
        """Analytical solution: v(t) = v0 - g*t."""
        return v0 - self.g * t


class FrictionMotion(ODESystem):
    """
    Motion with linear drag (parachute model).

    Equation of motion:
        dv/dt = a - b*v

    At terminal velocity, dv/dt = 0, so v_terminal = a/b.

    State: u = [v]

    Parameters
    ----------
    a : float
        Driving acceleration [m/s²].
    b : float
        Drag coefficient [1/s].

    Examples
    --------
    >>> system = FrictionMotion(a=10.0, b=1.0)
    >>> t, u = Solver(Euler()).solve(system, u0=[0.0], t0=0, tf=10, h=0.01)
    >>> v = u[:, 0]
    """

    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __call__(self, u, t):
        v = u[0]
        return [self.a - self.b * v]

    def analytical(self, t, v0=0.0):
        """Analytical solution: v(t) = a/b - (a/b - v0)*exp(-b*t)."""
        return self.a/self.b - (self.a/self.b - v0) * np.exp(-self.b * t)

    @property
    def terminal_velocity(self):
        """Terminal velocity: v_t = a/b."""
        return self.a / self.b


class ProjectileMotion(ODESystem):
    """
    Projectile motion with optional air resistance.

    Without drag (friction=False):
        dx/dt  = vx
        dvx/dt = 0
        dy/dt  = vy
        dvy/dt = -g

    With quadratic drag (friction=True):
        dx/dt  = vx
        dvx/dt = -B * |v| * vx
        dy/dt  = vy
        dvy/dt = -g - B * |v| * vy

    State: u = [x, vx, y, vy]

    Parameters
    ----------
    g : float
        Gravitational acceleration [m/s²]. Default: 9.81.
    friction : bool
        Whether to include air resistance. Default: False.
    B : float
        Drag coefficient [1/m]. Default: 0.

    Examples
    --------
    >>> import numpy as np
    >>> system = ProjectileMotion(g=9.81, friction=True, B=4e-5)
    >>> theta = np.radians(45)
    >>> v0 = 700.0
    >>> u0 = [0, v0*np.cos(theta), 0, v0*np.sin(theta)]
    >>> t, u = Solver(Euler()).solve(system, u0=u0, t0=0, tf=120, h=0.01)
    >>> x, y = u[:, 0], u[:, 2]
    """

    def __init__(self, g=9.81, friction=False, B=0.0):
        self.g       = g
        self.friction = friction
        self.B       = B

    def __call__(self, u, t):
        x, vx, y, vy = u
        g, B = self.g, self.B

        if self.friction:
            speed = np.sqrt(vx**2 + vy**2)
            return [vx,
                    -B * speed * vx,
                    vy,
                    -g - B * speed * vy]
        else:
            return [vx, 0.0, vy, -g]

    def max_range(self, u):
        """
        Estimate the horizontal range by finding where y first goes negative.

        Parameters
        ----------
        u : np.ndarray, shape (N, 4)
            State array from solver.

        Returns
        -------
        x_range : float
            Approximate horizontal range [m].
        """
        for i, y in enumerate(u[:, 2]):
            if y < 0.0 and i > 0:
                return u[i - 1, 0]
        return u[-1, 0]

    def max_height(self, u):
        """
        Estimate the maximum height reached.

        Parameters
        ----------
        u : np.ndarray, shape (N, 4)
            State array from solver.

        Returns
        -------
        y_max : float
            Maximum height [m].
        """
        return np.max(u[:, 2])
