"""
ollin.numerical.differentiation
--------------------------------------
Numerical differentiation using finite differences.

All methods share the same interface:
    diff = Method(f)
    diff.set_point(x0, h)
    result = diff.solve()

Available methods
-----------------
Forward   : Forward difference  O(h)
Backward  : Backward difference O(h)
Central   : Central difference  O(h²)

Original implementations: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/physicspy
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np


class Difference:
    """
    Abstract base class for finite difference methods.

    Parameters
    ----------
    f : callable
        Function to differentiate: f(x) -> float or array.
    """

    def __init__(self, f):
        if not callable(f):
            raise ValueError("f must be callable.")
        self.f = f

    def set_point(self, x0, h):
        """
        Set the evaluation point and step size.

        Parameters
        ----------
        x0 : float or array-like
            Point at which to evaluate the derivative.
        h : float
            Step size.
        """
        self.x0 = np.asarray(x0, dtype=float)
        self.h  = h

    def solve(self):
        raise NotImplementedError


class Forward(Difference):
    """
    Forward difference: f'(x) ≈ (f(x+h) - f(x)) / h

    First-order accuracy O(h).
    """

    def solve(self):
        f, x0, h = self.f, self.x0, self.h
        return (f(x0 + h) - f(x0)) / h


class Backward(Difference):
    """
    Backward difference: f'(x) ≈ (f(x) - f(x-h)) / h

    First-order accuracy O(h).
    """

    def solve(self):
        f, x0, h = self.f, self.x0, self.h
        return (f(x0) - f(x0 - h)) / h


class Central(Difference):
    """
    Central difference: f'(x) ≈ (f(x+h) - f(x-h)) / (2h)

    Second-order accuracy O(h²). More accurate than
    Forward or Backward for the same step size.
    """

    def solve(self):
        f, x0, h = self.f, self.x0, self.h
        return (f(x0 + h) - f(x0 - h)) / (2 * h)
