"""
ollin.systems.molecular
-----------------------------
Molecular dynamics: Lennard-Jones potential and 2D MD simulation.

The Lennard-Jones potential models van der Waals interactions:

    U(r) = 4*epsilon * [(sigma/r)^12 - (sigma/r)^6]

The 12-6 form gives a repulsive core (r^-12) and an attractive
well (r^-6) with minimum at r = 2^(1/6) * sigma.

This module illustrates that the correspondence principle scales
to N-body interacting systems: each particle has identity (its
index), state (position and velocity), and dynamics (Newton's
law with Lennard-Jones forces from all other particles).

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import PhysicalSystem


class LennardJones(PhysicalSystem):
    """
    Lennard-Jones pair potential.

    U(r) = 4*epsilon * [(sigma/r)^12 - (sigma/r)^6]
    F(r) = (24*epsilon/r) * [2*(sigma/r)^12 - (sigma/r)^6]

    Parameters
    ----------
    sigma : float
        Distance at which U=0; related to particle size [Angstrom].
    epsilon : float
        Depth of the potential well [kJ/mol].

    Examples
    --------
    >>> lj = LennardJones(sigma=3.405, epsilon=0.996)
    >>> r = np.linspace(3.0, 10.0, 100)
    >>> U = lj(r)        # potential energy
    >>> F = lj.force(r)  # magnitude of force
    >>> r_min = lj.r_min # equilibrium distance
    """

    def __init__(self, sigma, epsilon):
        self.sigma   = sigma
        self.epsilon = epsilon

    def __call__(self, r):
        """
        Compute potential energy U(r).

        Parameters
        ----------
        r : float or np.ndarray
            Interparticle distance(s).

        Returns
        -------
        U : float or np.ndarray
            Potential energy [kJ/mol].
        """
        s_r = self.sigma / r
        return 4 * self.epsilon * (s_r**12 - s_r**6)

    def force(self, r):
        """
        Compute force magnitude F(r) = -dU/dr.

        Parameters
        ----------
        r : float or np.ndarray
            Interparticle distance(s).

        Returns
        -------
        F : float or np.ndarray
            Force magnitude [kJ/(mol*Angstrom)].
        """
        s_r = self.sigma / r
        return (24 * self.epsilon / r) * (2 * s_r**12 - s_r**6)

    @property
    def r_min(self):
        """Equilibrium distance r_min = 2^(1/6) * sigma."""
        return 2**(1/6) * self.sigma

    @property
    def well_depth(self):
        """Potential well depth = epsilon."""
        return self.epsilon


class PeriodicBox(PhysicalSystem):
    """
    Periodic boundary conditions for MD simulation.

    Particles that exit one side of the box re-enter
    from the opposite side. Minimum image convention
    is used for distance calculations.

    Parameters
    ----------
    L : float
        Box side length [Angstrom].

    Examples
    --------
    >>> box = PeriodicBox(L=10.0)
    >>> x_wrapped = box.wrap(x)
    >>> dx = box.minimum_image(x_i - x_j)
    """

    def __init__(self, L):
        self.L = L

    def wrap(self, r):
        """Apply periodic boundary conditions to positions."""
        return r % self.L

    def minimum_image(self, dr):
        """
        Apply minimum image convention to a displacement vector.

        Parameters
        ----------
        dr : np.ndarray
            Displacement vector(s).

        Returns
        -------
        dr_min : np.ndarray
            Displacement with minimum image convention applied.
        """
        return dr - self.L * np.rint(dr / self.L)


class MolecularDynamics2D(PhysicalSystem):
    """
    2D molecular dynamics simulation with Lennard-Jones potential.

    Uses the Velocity Verlet algorithm and optional Berendsen
    thermostat for temperature control.

    Parameters
    ----------
    N : int
        Number of particles.
    L : float
        Box side length [Angstrom].
    sigma : float
        LJ sigma parameter [Angstrom].
    epsilon : float
        LJ epsilon parameter [kJ/mol].
    mass : float
        Particle mass [g/mol].
    temperature : float
        Target temperature [K].
    dt : float
        Time step [s].

    Examples
    --------
    >>> md = MolecularDynamics2D(N=64, L=20.0, sigma=3.405,
    ...                           epsilon=0.996, mass=39.95,
    ...                           temperature=119.8, dt=1e-14)
    >>> md.initialize()
    >>> for step in range(1000):
    ...     md.step()
    >>> X, V = md.positions, md.velocities
    """

    # Physical constants
    NA = 6.02214076e23   # mol^-1
    kB = 1.380649e-23    # J/K

    def __init__(self, N, L, sigma, epsilon, mass,
                 temperature, dt):
        self.N           = N
        self.L           = L
        self.sigma       = sigma
        self.epsilon     = epsilon
        self.mass        = mass
        self.temperature = temperature
        self.dt          = dt

        self.box = PeriodicBox(L / sigma)   # reduced units
        self.lj  = LennardJones(1.0, 1.0)  # reduced units

        self._reduce_units()

    def _reduce_units(self):
        """Convert to Lennard-Jones reduced units."""
        m_kg   = self.mass * 1e-3 / self.NA
        e_J    = self.epsilon * 1e3 / self.NA
        self.t_unit    = self.sigma * 1e-10 * np.sqrt(m_kg / e_J)
        self.temp_unit = e_J / self.kB
        self.dt_red    = self.dt / self.t_unit
        self.temp_red  = self.temperature / self.temp_unit
        self.box_red   = self.L / self.sigma
        self.rcut      = self.box_red / 2.0

    def _lattice_positions(self):
        """Initialize particles on a square lattice."""
        n   = int(np.ceil(np.sqrt(self.N)))
        nf  = 1.0 / n
        r   = 0.01
        cells = [[i*nf + 0.5*nf + r*np.random.rand(),
                  j*nf + 0.5*nf + r*np.random.rand()]
                 for i in range(n) for j in range(n)]
        np.random.shuffle(cells)
        X = np.array(cells[:self.N]) * self.box_red
        return X

    def _initial_velocities(self):
        """Initialize velocities at target temperature."""
        V  = np.random.rand(self.N, 2) - 0.5
        V -= V.mean(axis=0)                          # remove COM motion
        V2 = np.sum(V**2) / self.N
        fs = np.sqrt(2 * self.temp_red / V2)         # scale to temperature
        return V * fs

    def _compute_forces(self):
        """Compute LJ forces on all particles (N^2 algorithm)."""
        F    = np.zeros((self.N, 2))
        Epot = 0.0
        rci6 = 1.0 / self.rcut**6
        Ecut = 4.0 * (rci6**2 - rci6)

        for i in range(self.N - 1):
            for j in range(i + 1, self.N):
                dr  = self.box.minimum_image(
                    self.positions[i] - self.positions[j])
                r2  = np.dot(dr, dr)
                if r2 < self.rcut**2:
                    r2i = 1.0 / r2
                    r6i = r2i**3
                    ff  = 48.0 * r2i * r6i * (r6i - 0.5)
                    F[i] += ff * dr
                    F[j] -= ff * dr
                    Epot += 4.0 * r6i * (r6i - 1.0) - Ecut

        return F, Epot * self.epsilon

    def initialize(self):
        """Set initial positions, velocities, and forces."""
        self.positions  = self._lattice_positions()
        self.velocities = self._initial_velocities()
        self.forces, self.potential_energy = self._compute_forces()
        self.step_count = 0

    def step(self, tau_berendsen=0.0):
        """
        Advance the simulation by one time step (Velocity Verlet).

        Parameters
        ----------
        tau_berendsen : float
            Berendsen thermostat coupling time [reduced units].
            Set to 0 for NVE (no thermostat).

        Returns
        -------
        Epot, Ekin, T : float
            Potential energy, kinetic energy, and temperature.
        """
        dt = self.dt_red

        # Velocity Verlet: update positions
        self.positions += (self.velocities * dt
                           + 0.5 * self.forces * dt**2)
        self.positions  = self.box.wrap(self.positions)

        # New forces
        F_new, Epot = self._compute_forces()

        # Update velocities
        self.velocities += 0.5 * (self.forces + F_new) * dt
        self.forces      = F_new

        # Kinetic energy and temperature
        V2   = np.sum(self.velocities**2)
        Ekin = 0.5 * V2 * self.epsilon
        T    = V2 / (2 * self.N) * self.temp_unit

        # Berendsen thermostat
        if tau_berendsen > 0:
            lam = np.sqrt(1 + (dt / tau_berendsen)
                          * (self.temperature / T - 1))
            self.velocities *= lam

        self.potential_energy = Epot
        self.kinetic_energy   = Ekin
        self.step_count      += 1

        return Epot, Ekin, T
