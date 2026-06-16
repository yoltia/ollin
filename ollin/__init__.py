"""
Ollin v2
============
An object-oriented framework for computational physics education.

The correspondence principle:

    Physical system     ->  Class (PhysicalSystem)
    Physical property   ->  Attribute
    Physical law        ->  Method
    ODE dynamics        ->  ODESystem + Solver + Integrator
    Universality        ->  Polymorphism

Quick start:
    from ollin.core import Solver, RungeKutta4
    from ollin.systems.mechanics.pendulum import NonlinearPendulum
    import numpy as np

    system = NonlinearPendulum(g=9.81, l=1.0, m=1.0)
    t, u = Solver(RungeKutta4()).solve(system, u0=[np.pi/4, 0], t0=0, tf=10, h=0.01)
"""

__version__ = "1.0.0"
__author__  = "Luis E. Sánchez González"

from .core import PhysicalSystem, ODESystem, Euler, EulerCromer, Verlet, RungeKutta4, Solver
