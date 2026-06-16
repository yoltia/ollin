"""
ollin.systems.gravity
--------------------------
Gravitational systems: planetary orbits, Kepler's third law,
elliptical orbits, and two/three-body problems.

Units: astronomical units (AU), years, solar masses.
With these units, GM_sun = 4*pi^2 AU^3/yr^2.

Correspondence principle in this module:
    - Each gravitational system is a class
    - Masses, gravitational parameters -> attributes
    - Newton's law of gravitation -> __call__ method

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import ODESystem


# ── Constants in astronomical units ────────────────────────────────
GM_SUN = 4 * np.pi**2   # AU^3 / yr^2


class PlanetaryOrbit(ODESystem):
    """
    Two-body gravitational orbit around the Sun (circular or elliptical).

    Equation of motion (Newton's law in 2D):
        d²x/dt² = -GM * x / r³
        d²y/dt² = -GM * y / r³

    where r = sqrt(x² + y²).

    State: u = [x, y, vx, vy]

    Parameters
    ----------
    name : str
        Planet name (for display purposes).
    GM : float, optional
        Gravitational parameter [AU³/yr²]. Default: 4*pi² (Sun).

    Examples
    --------
    >>> earth = PlanetaryOrbit(name='Earth')
    >>> u0 = [1.0, 0.0, 0.0, 2*np.pi]   # circular orbit at 1 AU
    >>> t, u = Solver(EulerCromer()).solve(earth, u0=u0, t0=0, tf=1, h=0.001)
    >>> x, y = u[:, 0], u[:, 1]
    """

    def __init__(self, name='Planet', GM=GM_SUN):
        self.name = name
        self.GM   = GM

    def __str__(self):
        return f"Planet: {self.name} | GM = {self.GM:.4f} AU³/yr²"

    def __call__(self, u, t):
        x, y, vx, vy = u
        r3 = (x**2 + y**2)**1.5
        return [vx,
                vy,
                -self.GM * x / r3,
                -self.GM * y / r3]

    def kepler_third_law(self, u, T):
        """
        Verify Kepler's third law: T²/a³ = constant.

        Parameters
        ----------
        u : np.ndarray, shape (N, 4)
            State array [x, y, vx, vy].
        T : float
            Orbital period [yr].

        Returns
        -------
        ratio : float
            T² / <r>³ [yr²/AU³]. Should be ≈ 1 for solar system.
        """
        r = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
        return round(T**2 / np.mean(r)**3, 4)


class EllipticalOrbit(ODESystem):
    """
    Elliptical planetary orbit with perihelion and aphelion.

    Uses the same gravitational law as PlanetaryOrbit but is
    initialized with perihelion/aphelion data for each planet.

    State: u = [x, y, vx, vy]

    Parameters
    ----------
    GM : float, optional
        Gravitational parameter [AU³/yr²]. Default: 4*pi².

    Examples
    --------
    >>> planet = EllipticalOrbit()
    >>> # Earth: perihelion=0.98 AU, aphelion=1.1 AU, T=1 yr, a=1 AU
    >>> v = EllipticalOrbit.perihelion_velocity(a=1.0, r1=0.98, r2=1.1, T=1.0)
    >>> u0 = [0.98, 0.0, 0.0, v]
    >>> t, u = Solver(EulerCromer()).solve(planet, u0=u0, t0=0, tf=2, h=0.001)
    """

    def __init__(self, GM=GM_SUN):
        self.GM = GM

    def __call__(self, u, t):
        x, y, vx, vy = u
        r3 = (x**2 + y**2)**1.5
        return [vx,
                vy,
                -self.GM * x / r3,
                -self.GM * y / r3]

    @staticmethod
    def perihelion_velocity(a, r1, r2, T):
        """
        Compute orbital velocity at perihelion.

        Parameters
        ----------
        a : float
            Semi-major axis [AU].
        r1 : float
            Perihelion distance [AU].
        r2 : float
            Aphelion distance [AU].
        T : float
            Orbital period [yr].

        Returns
        -------
        v : float
            Speed at perihelion [AU/yr].
        """
        return (2 * np.pi * a / T) * np.sqrt((2 * a * r2) / (r1 * (r1 + r2)))


class TwoBodyProblem(ODESystem):
    """
    Gravitational two-body problem: one planet orbiting the Sun.

    Identical to PlanetaryOrbit but with explicit sign convention
    to make the attractive nature of gravity clear in the code.

    State: u = [x, y, vx, vy]

    Parameters
    ----------
    GM : float, optional
        Gravitational parameter [AU³/yr²]. Default: 4*pi².
    """

    def __init__(self, GM=GM_SUN):
        self.GM = GM

    def __call__(self, u, t):
        x, y, vx, vy = u
        r3 = (x**2 + y**2)**1.5
        return [vx, vy,
                -self.GM * x / r3,
                -self.GM * y / r3]


class ThreeBodyProblem(ODESystem):
    """
    Gravitational three-body problem: Sun + two planets.

    Each planet feels the gravitational pull of the Sun and
    of the other planet. This is the system used for
    Sun-Earth-Jupiter and Sun-Earth-Moon simulations.

    State: u = [x0, y0, x1, y1, vx0, vy0, vx1, vy1]
        where 0 = planet 0, 1 = planet 1.

    Parameters
    ----------
    Ms : float
        Solar mass [kg] (used only for mass ratios).
    Mp0 : float
        Mass of planet 0 [kg].
    Mp1 : float
        Mass of planet 1 [kg].

    Examples
    --------
    >>> import numpy as np
    >>> Ms  = 2e30;  Mj = 1.9e27;  Me = 6e24
    >>> system = ThreeBodyProblem(Ms, Mj, Me)
    >>>
    >>> re, rj = 1.0, 5.2
    >>> ve = 2*np.pi
    >>> vj = 2*np.pi*rj / 11.86
    >>> u0 = [re, 0, rj, 0, 0, ve, 0, vj]
    >>> t, u = Solver(EulerCromer()).solve(system, u0=u0, t0=0, tf=12, h=0.001)
    >>> x_earth, y_earth = u[:, 0], u[:, 1]
    >>> x_jup,   y_jup   = u[:, 2], u[:, 3]
    """

    def __init__(self, Ms, Mp0, Mp1):
        self.GM   = GM_SUN
        self.GMp0 = GM_SUN * (Mp0 / Ms)
        self.GMp1 = GM_SUN * (Mp1 / Ms)

    def __call__(self, u, t):
        x0, y0, x1, y1, vx0, vy0, vx1, vy1 = u

        r0  = (x0**2 + y0**2)**1.5
        r1  = (x1**2 + y1**2)**1.5
        r01 = ((x0 - x1)**2 + (y0 - y1)**2)**1.5

        ax0 = (-self.GM  * x0 / r0
               - self.GMp0 * (x0 - x1) / r01)
        ay0 = (-self.GM  * y0 / r0
               - self.GMp0 * (y0 - y1) / r01)
        ax1 = (-self.GM  * x1 / r1
               - self.GMp1 * (x1 - x0) / r01)
        ay1 = (-self.GM  * y1 / r1
               - self.GMp1 * (y1 - y0) / r01)

        return [vx0, vy0, vx1, vy1, ax0, ay0, ax1, ay1]


# ── Convenience: solar system data ─────────────────────────────────

SOLAR_SYSTEM = {
    "Mercury": {"radius": 0.387, "period": 0.241,
                "perihelion": 0.307, "aphelion": 0.467,
                "diameter": 3.3e-3, "color": "#b5b5b5"},
    "Venus":   {"radius": 0.720, "period": 0.615,
                "perihelion": 0.718, "aphelion": 0.728,
                "diameter": 8.1e-3, "color": "#d23100"},
    "Earth":   {"radius": 1.000, "period": 1.000,
                "perihelion": 0.983, "aphelion": 1.017,
                "diameter": 8.1e-3, "color": "#325bff"},
    "Mars":    {"radius": 1.524, "period": 1.881,
                "perihelion": 1.381, "aphelion": 1.666,
                "diameter": 4.5e-3, "color": "#b20000"},
    "Jupiter": {"radius": 5.203, "period": 11.862,
                "perihelion": 4.951, "aphelion": 5.455,
                "diameter": 9.5e-2, "color": "#ebebd2"},
    "Saturn":  {"radius": 9.537, "period": 29.457,
                "perihelion": 9.048, "aphelion": 10.12,
                "diameter": 8.0e-2, "color": "#ebcd82"},
}
