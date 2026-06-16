"""
ollin.numerical.integration
---------------------------------
Numerical integration methods for definite integrals.

All integrators share the same interface:
    integrator = Method(f)
    integrator.set_limits(a, b, dx)
    result = integrator.solve()

Available methods
-----------------
Riemann      : Left Riemann sum
Midpoint     : Midpoint rule
Trapeze      : Trapezoidal rule
Simpson13    : Simpson's 1/3 rule
Simpson38    : Simpson's 3/8 rule
MonteCarlo   : Monte Carlo integration

Original implementations: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/physicspy
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np


class Integration:
    """
    Abstract base class for numerical integration methods.

    Parameters
    ----------
    f : callable
        Function to integrate: f(x) -> float.
    """

    def __init__(self, f):
        if not callable(f):
            raise ValueError("f must be callable.")
        self.f = f

    def set_limits(self, a, b, dx):
        """
        Set integration limits and step size.

        Parameters
        ----------
        a : float
            Lower limit.
        b : float
            Upper limit.
        dx : float
            Step size (determines N = (b-a)/dx points).
        """
        if a > b:
            raise ValueError("Wrong limits: a > b")
        if a == b:
            raise ValueError("Wrong limits: a = b (integral = 0)")
        if dx <= 0:
            raise ValueError("Step size dx must be positive.")
        self.a  = a
        self.b  = b
        self.dx = dx
        self.N  = int((b - a) / dx)

    def solve(self):
        """
        Compute the integral using the subclass advance() method.

        Returns
        -------
        result : float
            Approximate value of the definite integral.
        """
        self.x = np.linspace(self.a, self.b, self.N + 1)
        S = np.zeros(self.N)
        for i in range(self.N):
            self.i = i
            S[i] = self.advance()
        return np.sum(S)

    def advance(self):
        raise NotImplementedError


class Riemann(Integration):
    """
    Left Riemann sum.

    integral ≈ sum f(x_i) * dx
    """

    def advance(self):
        f, x, i = self.f, self.x, self.i
        dx = x[i+1] - x[i]
        return f(self.a if i == 0 else x[i]) * dx


class Midpoint(Integration):
    """
    Midpoint rule.

    integral ≈ sum f((x_i + x_{i+1})/2) * dx
    """

    def advance(self):
        f, x, i = self.f, self.x, self.i
        dx = x[i+1] - x[i]
        return f(self.a + dx/2 + i*dx) * dx


class Trapeze(Integration):
    """
    Trapezoidal rule.

    integral ≈ (f(a) + f(b))/2 * dx + sum f(x_i) * dx
    """

    def advance(self):
        f, x, i = self.f, self.x, self.i
        dx = x[i+1] - x[i]
        if i == 0:
            return 0.5 * (f(self.a) + f(self.b)) * dx
        return f(x[i]) * dx


class Simpson13(Integration):
    """
    Simpson's 1/3 rule.

    Requires an even number of intervals.
    Accuracy: O(dx^4).
    """

    def advance(self):
        f, x, i = self.f, self.x, self.i
        dx = x[i+1] - x[i]
        if i == 0:
            return (f(self.a) + f(self.b)) * (dx / 3)
        return (2 if i % 2 == 0 else 4) * f(x[i]) * (dx / 3)


class Simpson38(Integration):
    """
    Simpson's 3/8 rule.

    Requires number of intervals divisible by 3.
    Accuracy: O(dx^4).
    """

    def advance(self):
        f, x, i = self.f, self.x, self.i
        dx = x[i+1] - x[i]
        if i == 0:
            return (f(self.a) + f(self.b)) * 3 * (dx / 8)
        return (2 if i % 3 == 0 else 3) * f(x[i]) * 3 * (dx / 8)


class MonteCarlo(Integration):
    """
    Monte Carlo integration.

    Estimates the integral by counting random points that
    fall below the curve f(x). Works for any integrable
    function, including irregular or high-dimensional ones.

    After solve(), the following attributes are available:
        self.x    : x-coordinates of random points
        self.y_in : y-values inside the area
        self.y_out: y-values outside the area
    """

    def solve(self):
        """
        Estimate the integral using N random points.

        Returns
        -------
        area : float
            Fraction of points inside the curve, scaled
            to the integration domain.
        """
        f, N = self.f, self.N
        a, b = self.a, self.b

        self.x = a + (b - a) * np.random.random(N)
        y_rand = f(a) + (f(b) - f(a)) * np.random.random(N)
        y_func = f(self.x)

        inside = y_rand <= y_func
        self.area  = inside.sum() / N
        self.y_in  = np.where(inside,  y_rand, np.nan)
        self.y_out = np.where(~inside, y_rand, np.nan)

        return self.area
