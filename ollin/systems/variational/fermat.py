"""
ollin.systems.variational.fermat
--------------------------------------
Fermat's principle of least time via Monte Carlo minimization.

This system is NOT an ODE system — it uses a variational
approach (Monte Carlo path optimization) rather than time
integration. It illustrates that the Ollin correspondence
principle extends beyond ODEs:

    Physical system   -> Fermat class
    Physical property -> refractive indices (attribute)
    Physical law      -> Fermat's principle (__call__ / advance)

The path y(x) between two points is optimized by randomly
perturbing intermediate points and accepting changes that
reduce the optical path length n * ds.

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import PhysicalSystem
from random import randint, random


class FermatPrinciple(PhysicalSystem):
    """
    Fermat's principle of least optical path.

    Finds the path of minimum optical path length between
    two points in a medium with two refractive indices
    (one on each side of the interface at x = (xi+xf)/2).

    Parameters
    ----------
    n : array-like of length 2
        Refractive indices [n1, n2] on each side of the interface.

    Examples
    --------
    >>> ray = FermatPrinciple(n=[1.0, 1.5])
    >>> ray.set_conditions(si=(0, 0), sf=(2, 1), N=6)
    >>> for _ in range(15000):
    ...     ray.advance()
    >>> n1_sin, n2_sin = ray.snell_law()
    >>> print(f"n1*sin(t1)={n1_sin:.4f}, n2*sin(t2)={n2_sin:.4f}")
    """

    def __init__(self, n):
        self.index = np.array(n)
        self.changed = False

    def set_conditions(self, si, sf, N):
        """
        Set boundary conditions and initialize random path.

        Parameters
        ----------
        si : tuple (x, y)
            Initial point.
        sf : tuple (x, y)
            Final point.
        N : int
            Number of intermediate segments.
        """
        self.xi, self.yi = si
        self.xf, self.yf = sf
        self.N = N

        self.x = np.linspace(self.xi, self.xf, self.N + 1)
        self.y = (self.yi
                  + (self.yf - self.yi) * np.random.random(self.N + 1))
        self.y[0]  = self.yi
        self.y[-1] = self.yf

        self.y_init = self.y.copy()

        # Assign refractive index to each segment
        self.n = np.zeros(self.N)
        half = self.N // len(self.index)
        for i in range(self.N):
            self.n[i] = (self.index[0] if i < half
                         else self.index[1])

    def _optical_path(self, i, y_i):
        """Compute local optical path length around point i."""
        lco  = (np.sqrt((y_i       - self.y[i-1])**2
                        + (self.x[i] - self.x[i-1])**2) * self.n[i-1])
        lco += (np.sqrt((y_i       - self.y[i+1])**2
                        + (self.x[i] - self.x[i+1])**2) * self.n[i])
        return lco

    def advance(self):
        """
        Attempt one Monte Carlo step.

        Randomly selects an interior point, proposes a small
        displacement, and accepts it if the optical path decreases.
        Sets self.changed = True if the step was accepted.
        """
        self.changed = False
        i = randint(1, self.N - 1)
        new_y = self.y[i] + 0.1 * (-1 + 2 * random())

        if self._optical_path(i, new_y) < self._optical_path(i, self.y[i]):
            self.y[i]    = new_y
            self.changed = True

    def snell_law(self):
        """
        Compute n1*sin(theta1) and n2*sin(theta2) at the interface.

        Returns
        -------
        n1_sin, n2_sin : float
            Should be approximately equal if Fermat's principle
            is correctly minimizing the optical path.
        """
        i  = self.N // 2
        h1 = np.sqrt((self.y[i] - self.y[0])**2
                     + (self.x[i] - self.x[0])**2)
        h2 = np.sqrt((self.y[i] - self.y[-1])**2
                     + (self.x[i] - self.x[-1])**2)
        n1_sin = self.n[0]  * (self.y[i] - self.y[0])  / h1
        n2_sin = self.n[-1] * (self.y[-1] - self.y[i]) / h2
        return n1_sin, n2_sin

    @property
    def optical_path_length(self):
        """Total optical path length of current trajectory."""
        total = 0.0
        for i in range(self.N):
            ds = np.sqrt((self.y[i+1] - self.y[i])**2
                         + (self.x[i+1] - self.x[i])**2)
            total += self.n[i] * ds
        return total
