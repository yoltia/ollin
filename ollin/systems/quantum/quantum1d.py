"""
ollin.systems.quantum.quantum1d
-------------------------------------
One-dimensional quantum mechanics via exact diagonalization.

Solves the time-independent Schrödinger equation:
    H psi = E psi

where the Hamiltonian is discretized using finite differences:
    T = -hbar²/(2m) * d²/dx²  (kinetic energy)
    V = V(x)                   (potential energy)

The kinetic operator becomes a tridiagonal matrix, making
the full Hamiltonian a sparse symmetric matrix that can be
diagonalized exactly with scipy.linalg.eigh.

Supported potentials
--------------------
- Harmonic oscillator:  V(x) = 1/2 m omega² x²
- Anharmonic (quartic): V(x) = 1/2 m omega² x² + lambda x⁴
- Infinite square well: V(x) = 0 inside, walls at boundaries
- Double well:          V(x) = -a x² + b x⁴
- Custom:               V(x) = any callable V(x)

This class illustrates the correspondence principle in
quantum mechanics: the quantum system is an object, its
physical parameters (hbar, m, omega) are attributes, and
the Hamiltonian construction and diagonalization are methods.

Original implementation: Luis E. Sánchez González (2024)
Part of Ollin: https://github.com/Luis2501/ollin
Migrated and extended for Ollin v1.
"""

import numpy as np
from ollin.core.system import PhysicalSystem
from scipy.linalg import eigh


class Quantum1D(PhysicalSystem):
    """
    One-dimensional quantum system solved by exact diagonalization.

    Parameters
    ----------
    x_min : float
        Left boundary of the spatial domain. Default: -6.
    x_max : float
        Right boundary of the spatial domain. Default: 6.
    N : int
        Number of grid points. Default: 1000.
    hbar : float
        Reduced Planck constant. Default: 1.0 (natural units).
    m : float
        Particle mass. Default: 1.0 (natural units).

    Attributes
    ----------
    x : np.ndarray
        Spatial grid.
    V : np.ndarray
        Potential energy on the grid.
    evals : np.ndarray
        Eigenvalues (energy levels) after solve().
    evecs : np.ndarray
        Eigenvectors (wavefunctions) after solve().

    Examples
    --------
    >>> system = Quantum1D(x_min=-6, x_max=6, N=1000)
    >>> system.harmonic_potential(omega=1.0)
    >>> system.solve(n_states=8)
    >>> for n, E in enumerate(system.evals):
    ...     print(f"n={n}  E={E:.4f}")
    """

    def __init__(self, x_min=-6, x_max=6, N=1000,
                 hbar=1.0, m=1.0):
        self.x    = np.linspace(x_min, x_max, N)
        self.dx   = self.x[1] - self.x[0]
        self.N    = N
        self.hbar = hbar
        self.m    = m
        self.V    = np.zeros(N)
        self.H    = None
        self.evals = None
        self.evecs = None

    # ── Potentials ---───────

    def harmonic_potential(self, omega=1.0):
        """
        Set harmonic oscillator potential.

        V(x) = 1/2 * m * omega² * x²

        Exact eigenvalues: E_n = hbar*omega*(n + 1/2)

        Parameters
        ----------
        omega : float
            Angular frequency [rad/s or natural units].
        """
        self.omega = omega
        self.V = 0.5 * self.m * omega**2 * self.x**2

    def quartic_potential(self, omega=1.0, lam=0.1):
        """
        Set anharmonic (quartic) potential.

        V(x) = 1/2 * m * omega² * x² + lambda * x⁴

        Perturbation theory (first order):
            E_n^(1) = lambda * <n|x^4|n>
                    = (3/2) * lambda * (hbar/m*omega)² * (2n² + 2n + 1)

        Parameters
        ----------
        omega : float
            Angular frequency.
        lam : float
            Quartic coupling constant.
        """
        self.omega = omega
        self.lam   = lam
        self.V = (0.5 * self.m * omega**2 * self.x**2
                  + lam * self.x**4)

    def infinite_well(self, L=None):
        """
        Set infinite square well potential.

        V(x) = 0 for x in domain, walls enforced by boundaries.

        Exact eigenvalues: E_n = (n+1)² * pi² * hbar² / (2*m*L²)

        Parameters
        ----------
        L : float, optional
            Well width. If None, uses x_max - x_min.
        """
        self.V = np.zeros(self.N)
        if L is not None:
            self.L_well = L

    def double_well(self, a=1.0, b=0.25):
        """
        Set double-well potential.

        V(x) = -a * x² + b * x⁴

        Parameters
        ----------
        a : float
            Depth parameter.
        b : float
            Quartic coefficient.
        """
        self.V = -a * self.x**2 + b * self.x**4

    def custom_potential(self, V_function):
        """
        Set an arbitrary potential from a callable.

        Parameters
        ----------
        V_function : callable
            Function V(x) -> array. Example:
            ``system.custom_potential(lambda x: 0.5*x**2)``
        """
        self.V = V_function(self.x)

    # ── Hamiltonian and solver ────────────────────────────────────

    def build_hamiltonian(self):
        """
        Build the Hamiltonian matrix H = T + V.

        Uses second-order finite differences for the kinetic term:
            T_{ii}   = hbar²/m/dx²
            T_{i,i±1} = -hbar²/(2m*dx²)
        """
        coeff   = self.hbar**2 / (2 * self.m * self.dx**2)
        diag    = 2 * coeff + self.V
        offdiag = -coeff * np.ones(self.N - 1)
        self.H  = (np.diag(diag)
                   + np.diag(offdiag, 1)
                   + np.diag(offdiag, -1))

    def solve(self, n_states=10):
        """
        Diagonalize the Hamiltonian and store eigenvalues/vectors.

        Wavefunctions are normalized using the trapezoidal rule:
            integral |psi(x)|² dx = 1

        Parameters
        ----------
        n_states : int
            Number of lowest energy states to compute.

        Returns
        -------
        evals : np.ndarray, shape (n_states,)
            Energy eigenvalues.
        evecs : np.ndarray, shape (N, n_states)
            Normalized wavefunctions. evecs[:, n] is psi_n(x).
        """
        self.build_hamiltonian()
        evals, evecs = eigh(self.H)
        self.evals = evals[:n_states]
        self.evecs = evecs[:, :n_states]

        # Normalize
        for n in range(n_states):
            norm = np.sqrt(
                np.trapezoid(np.abs(self.evecs[:, n])**2, self.x))
            self.evecs[:, n] /= norm

        return self.evals, self.evecs

    # ── Physical observables ──────────────────────────────────────

    def expectation_value(self, observable, n):
        """
        Compute <n|O|n> for a given observable O.

        Parameters
        ----------
        observable : np.ndarray, shape (N,)
            Observable values on the grid (e.g. self.x, self.x**2).
        n : int
            Quantum number of the state.

        Returns
        -------
        <O> : float
        """
        psi = self.evecs[:, n]
        return np.trapezoid(np.abs(psi)**2 * observable, self.x)

    def probability_density(self, n):
        """
        Return |psi_n(x)|² for state n.

        Parameters
        ----------
        n : int
            Quantum number.

        Returns
        -------
        rho : np.ndarray, shape (N,)
        """
        return np.abs(self.evecs[:, n])**2

    def harmonic_exact(self, n_states=10):
        """
        Exact harmonic oscillator energies for comparison.

        E_n = hbar * omega * (n + 1/2)

        Parameters
        ----------
        n_states : int
            Number of levels.

        Returns
        -------
        E_exact : np.ndarray
        """
        if not hasattr(self, 'omega'):
            raise AttributeError(
                "Set harmonic_potential first to define omega.")
        n = np.arange(n_states)
        return self.hbar * self.omega * (n + 0.5)
