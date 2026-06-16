"""
ollin.numerical.equations
-------------------------------
Root-finding methods for algebraic equations f(x) = 0.

All solvers share the same interface:
    solver = Method(f, df=None)
    solver.set_conditions(x0, tol, maxiter)
    root = solver.solve()

Available methods
-----------------
Bisection      : Bisection method (requires interval)
NewtonRaphson  : Newton-Raphson method (requires derivative)
Secant         : Secant method (no derivative needed)

Original implementations: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/physicspy
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from math import log10


class EquationSolver:
    """
    Abstract base class for algebraic equation solvers.

    Parameters
    ----------
    f : callable
        Function f(x) whose root is sought.
    df : callable, optional
        Derivative f'(x). Required for Newton-Raphson.
    """

    def __init__(self, f, df=None):
        if not callable(f):
            raise ValueError("f must be callable.")
        self.f  = f
        self.df = df

    def set_conditions(self, x0, tol, maxiter=100):
        """
        Set initial conditions for the solver.

        Parameters
        ----------
        x0 : float or list/tuple of two floats
            Initial point (Newton, Secant) or interval [a,b] (Bisection).
        tol : float
            Convergence tolerance.
        maxiter : int
            Maximum number of iterations. Default: 100.
        """
        self.x0      = x0
        self.tol     = tol
        self.maxiter = maxiter

    def solve(self):
        raise NotImplementedError


class Bisection(EquationSolver):
    """
    Bisection method.

    Requires an interval [a, b] where f(a) and f(b) have
    opposite signs. Guaranteed to converge.

    Examples
    --------
    >>> solver = Bisection(lambda x: x**2 - 2)
    >>> solver.set_conditions([1.0, 2.0], tol=1e-8)
    >>> root = solver.solve()   # ≈ sqrt(2)
    """

    def solve(self):
        a, b   = self.x0
        f, tol = self.f, self.tol

        if a > b:
            raise ValueError("Interval badly defined: a > b")
        if f(a) * f(b) >= 0:
            raise ValueError(
                "f must change sign on [a, b]: f(a)*f(b) >= 0")
        if tol <= 0:
            raise ValueError("Tolerance must be positive.")

        x = (a + b) / 2.0
        while True:
            if b - a < tol:
                return x
            if np.sign(f(a)) * np.sign(f(x)) > 0:
                a = x
            else:
                b = x
            x = (a + b) / 2.0


class NewtonRaphson(EquationSolver):
    """
    Newton-Raphson method.

    Requires the derivative df. Converges quadratically
    near the root when the derivative is non-zero.

    Parameters
    ----------
    f : callable
        Function f(x).
    df : callable
        Derivative f'(x). Required.

    Examples
    --------
    >>> solver = NewtonRaphson(lambda x: x**2 - 2,
    ...                        df=lambda x: 2*x)
    >>> solver.set_conditions(1.5, tol=1e-10, maxiter=50)
    >>> root = solver.solve()
    """

    def solve(self):
        if self.df is None:
            raise ValueError(
                "Newton-Raphson requires the derivative df.")

        x, f, df = self.x0, self.f, self.df
        tol, maxiter = self.tol, self.maxiter

        for _ in range(maxiter):
            dfx = df(x)
            if dfx == 0:
                raise ZeroDivisionError(
                    f"Derivative is zero at x = {x}")
            dx = -f(x) / dfx
            x  = x + dx
            if abs(dx / x) < tol and abs(f(x)) < tol:
                return x

        raise RuntimeError(
            f"No convergence after {maxiter} iterations.")


class Secant(EquationSolver):
    """
    Secant method.

    Does not require the derivative. Uses two initial points
    and approximates the derivative by finite differences.
    Converges superlinearly (order ≈ 1.618).

    Examples
    --------
    >>> solver = Secant(lambda x: x**2 - 2)
    >>> solver.set_conditions([1.0, 2.0], tol=1e-8, maxiter=50)
    >>> root = solver.solve()
    """

    def solve(self):
        a, b = self.x0
        f, tol, maxiter = self.f, self.tol, self.maxiter

        for _ in range(maxiter):
            fa, fb = f(a), f(b)
            denom  = fb - fa
            if denom == 0:
                raise ZeroDivisionError(
                    f"Zero denominator at x = {b}")
            x  = b - fb * (b - a) / denom
            er = abs(x - b) / abs(x) if x != 0 else abs(x - b)
            if er < tol:
                return x
            a, b = b, x

        return x
