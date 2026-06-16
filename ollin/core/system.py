"""
ollin.core.system
---------------------
Base classes for all physical systems in Ollin.

Two levels of abstraction:

PhysicalSystem (abstract)
    The most general level. Any physical system has:
    - Identity    -> class instance
    - State       -> attributes
    - Dynamics    -> methods

    This applies universally: pendulums, quantum systems,
    molecular dynamics, stochastic walkers, variational
    problems. ALL of them are PhysicalSystem subclasses.

ODESystem(PhysicalSystem) (abstract)
    A specialization for systems whose dynamics are
    governed by a first-order ODE:

        du/dt = f(u, t)

    Subclasses must implement __call__(u, t) returning f(u,t).
    These systems work directly with Solver + Integrator.

Why two levels?
---------------
The correspondence principle is general:
    physical system <-> class
    physical property <-> attribute
    physical law <-> method

But the ODE interface (du/dt = f(u,t)) is a specific
mathematical structure. Quantum1D solves an eigenvalue
problem. MolecularDynamics2D uses its own Verlet loop.
FermatPrinciple uses Monte Carlo. None of these are ODEs,
but all of them ARE physical systems.

Making this explicit in the class hierarchy is itself
a pedagogical contribution: it shows that OOP can represent
the full diversity of physical systems, not just ODEs.
"""

from abc import ABC, abstractmethod


class PhysicalSystem(ABC):
    """
    Abstract base class for ALL physical systems.

    A physical system in Ollin is anything that has:
    - Identity: it is THIS system, not another of the same type
    - State: physical properties encoded as attributes
    - Dynamics: physical laws encoded as methods

    This class imposes no mathematical structure on the dynamics.
    Subclasses define their own interface depending on the type
    of problem (ODE, eigenvalue, Monte Carlo, MD, etc.).

    Subclasses
    ----------
    ODESystem : for systems governed by du/dt = f(u, t)
    Quantum1D : for eigenvalue problems (H psi = E psi)
    MolecularDynamics2D : for N-body MD simulations
    FermatPrinciple : for variational problems

    Examples
    --------
    Any class that represents a physical system should
    inherit from PhysicalSystem, even if it does not
    use the Solver-Integrator pipeline:

    >>> class MyQuantumSystem(PhysicalSystem):
    ...     def __init__(self, omega):
    ...         self.omega = omega   # attribute: physical property
    ...     def solve(self):
    ...         ...                  # method: physical law
    """
    pass


class ODESystem(PhysicalSystem):
    """
    Abstract base class for ODE-governed physical systems.

    A specialization of PhysicalSystem for systems whose
    time evolution is governed by:

        du/dt = f(u, t)

    Subclasses must implement __call__(u, t) returning f(u, t).
    This interface allows any ODESystem to be used with
    any Solver and any Integrator — this is polymorphism
    in action, and it reflects a physical truth: the
    time-integration algorithm is independent of the physics.

    Parameters
    ----------
    None at this level. Subclasses define physical parameters
    as instance attributes in __init__.

    Examples
    --------
    >>> class FreeParticle(ODESystem):
    ...     def __init__(self, mass):
    ...         self.mass = mass         # attribute: physical property
    ...     def __call__(self, u, t):
    ...         x, v = u
    ...         return [v, 0.0]          # method: equation of motion
    """

    @abstractmethod
    def __call__(self, u, t):
        """
        Evaluate the right-hand side of du/dt = f(u, t).

        Parameters
        ----------
        u : array-like
            Current state vector.
        t : float
            Current time.

        Returns
        -------
        dudt : list or array-like
            Time derivatives of the state vector.
        """
        pass
