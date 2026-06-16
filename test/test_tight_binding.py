"""
tests/test_tight_binding.py
-----------------------------
Test suite for ollin.systems.condensed.tight_binding

Tests verify:
1. Correspondence principle — all classes inherit PhysicalSystem
2. TightBinding base class — Hamiltonian, solve, DOS
3. TightBinding1D — band structure, bandwidth, band edges
4. SSH — winding number, gap, edge states, phase transition
5. SquareLattice — eigenvalue count, bandwidth
6. Graphene — Dirac cone, Fermi velocity, k-points

Run with:
    pytest tests/test_tight_binding.py -v
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ollin.core.system import PhysicalSystem
from ollin.systems.condensed.tight_binding import (
    TightBinding, TightBinding1D, SSH, SquareLattice, Graphene)


# --- Correspondence principle -----------------------------------------

class TestCorrespondencePrinciple:
    """All tight-binding classes must be PhysicalSystem instances."""

    def test_tight_binding_is_physical_system(self):
        assert issubclass(TightBinding, PhysicalSystem)

    def test_tight_binding_1d_is_physical_system(self):
        assert issubclass(TightBinding1D, PhysicalSystem)

    def test_ssh_is_physical_system(self):
        assert issubclass(SSH, PhysicalSystem)

    def test_square_lattice_is_physical_system(self):
        assert issubclass(SquareLattice, PhysicalSystem)

    def test_graphene_is_physical_system(self):
        assert issubclass(Graphene, PhysicalSystem)

    def test_hierarchy(self):
        """SSH, TightBinding1D, etc. must inherit from TightBinding."""
        assert issubclass(SSH, TightBinding)
        assert issubclass(TightBinding1D, TightBinding)
        assert issubclass(SquareLattice, TightBinding)
        assert issubclass(Graphene, TightBinding)


# --- TightBinding base ------------------------------------------------

class TestTightBindingBase:
    """Base class: Hamiltonian construction and diagonalization."""

    def test_two_site_eigenvalues(self):
        """Two sites with hopping t=-1: E = ±1."""
        tb = TightBinding()
        tb.add_site([0, 0], eps=0.0)
        tb.add_site([1, 0], eps=0.0)
        tb.add_hopping(0, 1, t=-1.0)
        E, _ = tb.solve()
        np.testing.assert_allclose(sorted(E), [-1.0, 1.0], atol=1e-10)

    def test_on_site_energy(self):
        """On-site energy shifts all eigenvalues by eps."""
        tb = TightBinding()
        tb.add_site([0], eps=2.0)
        tb.add_site([1], eps=2.0)
        tb.add_hopping(0, 1, t=-1.0)
        E, _ = tb.solve()
        np.testing.assert_allclose(sorted(E), [1.0, 3.0], atol=1e-10)

    def test_hamiltonian_hermitian(self):
        """Hamiltonian must be Hermitian."""
        tb = TightBinding()
        for i in range(3):
            tb.add_site([i], eps=float(i)*0.5)
        tb.add_hopping(0, 1, t=-1.0)
        tb.add_hopping(1, 2, t=-0.5)
        H = tb.hamiltonian()
        np.testing.assert_allclose(H, H.conj().T, atol=1e-12)

    def test_n_sites(self):
        tb = TightBinding()
        for i in range(5):
            tb.add_site([i])
        assert tb.n_sites == 5

    def test_conjugate_hopping(self):
        """add_hopping with conjugate=True must add both directions."""
        tb = TightBinding()
        tb.add_site([0]); tb.add_site([1])
        tb.add_hopping(0, 1, t=-1.0, conjugate=True)
        H = tb.hamiltonian()
        assert np.isclose(H[0, 1], H[1, 0].conj())

    def test_solve_eigenvalue_count(self):
        N = 6
        tb = TightBinding()
        for i in range(N):
            tb.add_site([i])
        for i in range(N-1):
            tb.add_hopping(i, i+1, t=-1.0)
        E, psi = tb.solve()
        assert len(E) == N
        assert psi.shape == (N, N)

    def test_wavefunctions_orthonormal(self):
        """Eigenvectors must be orthonormal."""
        tb = TightBinding()
        for i in range(4):
            tb.add_site([i])
        for i in range(3):
            tb.add_hopping(i, i+1, t=-1.0)
        _, psi = tb.solve()
        overlap = psi.conj().T @ psi
        np.testing.assert_allclose(overlap, np.eye(4), atol=1e-10)

    def test_dos_normalization(self):
        """DOS must integrate to 1."""
        chain = TightBinding1D(N=20, t=1.0)
        E_grid, dos = chain.dos(n_points=1000, sigma=0.1)
        dE = E_grid[1] - E_grid[0]
        integral = np.sum(dos) * dE
        assert abs(integral - 1.0) < 0.05

    def test_empty_model_raises(self):
        """Solving empty model must raise ValueError."""
        tb = TightBinding()
        with pytest.raises((ValueError, Exception)):
            tb.solve()


# --- TightBinding1D ---------------------------------------------------

class TestTightBinding1D:
    """1D chain: band structure and physical properties."""

    def test_eigenvalue_count(self):
        chain = TightBinding1D(N=15, t=1.0)
        E, _ = chain.solve()
        assert len(E) == 15

    def test_bandwidth(self):
        """W = 4|t| for 1D chain."""
        for t in [1.0, 2.0, 0.5]:
            chain = TightBinding1D(N=20, t=t)
            assert np.isclose(chain.bandwidth, 4*t, atol=0.01)

    def test_band_edges(self):
        """Eigenvalues must lie within band edges."""
        chain = TightBinding1D(N=30, t=1.0, eps=1.0)
        E, _ = chain.solve()
        lo, hi = chain.band_edges
        assert E.min() >= lo - 0.1
        assert E.max() <= hi + 0.1

    def test_analytical_vs_numerical(self):
        """
        Numerical eigenvalues must match analytical band E(k)=-2t cos(ka)
        for periodic boundary conditions.
        """
        N = 20
        chain = TightBinding1D(N=N, t=1.0, periodic=True)
        E_num, _ = chain.solve()
        k_vals   = 2*np.pi*np.arange(N)/(N)
        E_ana    = -2*1.0*np.cos(k_vals)
        np.testing.assert_allclose(
            np.sort(E_num), np.sort(E_ana), atol=1e-8)

    def test_band_structure_shape(self):
        chain = TightBinding1D(N=10, t=1.0)
        k, Ek = chain.band_structure(nk=200)
        assert k.shape == (200,)
        assert Ek.shape == (200,)

    def test_band_structure_symmetry(self):
        """E(k) must be symmetric: E(-k) = E(k)."""
        chain = TightBinding1D(N=10, t=1.0)
        k, Ek = chain.band_structure(nk=201)
        mid = len(k) // 2
        np.testing.assert_allclose(Ek[:mid], Ek[-mid:][::-1], atol=1e-10)

    def test_on_site_energy_shifts_band(self):
        """Adding eps shifts the entire band by eps."""
        c0 = TightBinding1D(N=10, t=1.0, eps=0.0)
        c1 = TightBinding1D(N=10, t=1.0, eps=2.0)
        E0, _ = c0.solve()
        E1, _ = c1.solve()
        np.testing.assert_allclose(E1 - E0, 2.0*np.ones(10), atol=1e-8)


# --- SSH model --------------------------------------------------------

class TestSSH:
    """SSH model: topology, gap, and edge states."""

    def test_trivial_winding_number(self):
        ssh = SSH(N=10, t1=1.0, t2=0.3)
        assert ssh.winding_number == 0

    def test_topological_winding_number(self):
        ssh = SSH(N=10, t1=0.3, t2=1.0)
        assert ssh.winding_number == 1

    def test_critical_winding_number(self):
        ssh = SSH(N=10, t1=1.0, t2=1.0)
        assert ssh.winding_number is None

    def test_gap_formula(self):
        """Gap = 2|t1 - t2|."""
        for t1, t2 in [(1.0, 0.3), (0.3, 1.0), (0.7, 1.5)]:
            ssh = SSH(N=10, t1=t1, t2=t2)
            assert np.isclose(ssh.gap, 2*abs(t1-t2), atol=1e-10)

    def test_trivial_no_edge_states(self):
        """Trivial phase must have no states near E=0."""
        ssh = SSH(N=20, t1=1.0, t2=0.3)
        E_edge, _ = ssh.edge_states(tol=0.05)
        assert len(E_edge) == 0, \
            f"Expected 0 edge states in trivial phase, got {len(E_edge)}"

    def test_topological_two_edge_states(self):
        """Topological phase must have exactly 2 states near E=0."""
        ssh = SSH(N=20, t1=0.3, t2=1.0)
        E_edge, _ = ssh.edge_states(tol=0.05)
        assert len(E_edge) == 2, \
            f"Expected 2 edge states in topological phase, got {len(E_edge)}"

    def test_edge_state_energies_near_zero(self):
        """Edge states must have |E| << gap."""
        ssh = SSH(N=25, t1=0.2, t2=1.0)
        E_edge, _ = ssh.edge_states(tol=0.1)
        assert len(E_edge) == 2
        np.testing.assert_allclose(E_edge, 0.0, atol=0.05)

    def test_edge_state_localization(self):
        """
        The two edge states together must be localized at the chain ends.
        Both states are degenerate and form symmetric/antisymmetric
        combinations, so we test the combined probability density.
        """
        ssh = SSH(N=30, t1=0.2, t2=1.0)
        _, psi_edge = ssh.edge_states(tol=0.05)
        assert psi_edge.shape[1] == 2, "Expected exactly 2 edge states"

        N = ssh.n_sites
        quarter = N // 4

        # Combined density of both edge states
        rho = (np.abs(psi_edge[:, 0])**2 + np.abs(psi_edge[:, 1])**2)

        # Weight in outer quarters vs center
        outer_weight = np.sum(rho[:quarter]) + np.sum(rho[-quarter:])
        center_weight = np.sum(rho[quarter:-quarter])

        assert outer_weight > center_weight, \
            f"Edge states not localized at ends: outer={outer_weight:.3f}, center={center_weight:.3f}"

    def test_site_count(self):
        """SSH with N unit cells has 2N sites."""
        for N in [5, 10, 20]:
            ssh = SSH(N=N, t1=0.5, t2=1.0)
            assert ssh.n_sites == 2*N

    def test_gap_closes_at_criticality(self):
        """Gap must be zero at t1=t2."""
        ssh = SSH(N=20, t1=1.0, t2=1.0)
        assert np.isclose(ssh.gap, 0.0, atol=1e-10)

    def test_topological_phase_transition(self):
        """Winding number changes at t1=t2."""
        t2_values = np.linspace(0.1, 2.0, 20)
        for t2 in t2_values:
            ssh = SSH(N=10, t1=1.0, t2=t2)
            if t2 < 1.0:
                assert ssh.winding_number == 0, f"t2={t2:.2f} should be trivial"
            elif t2 > 1.0:
                assert ssh.winding_number == 1, f"t2={t2:.2f} should be topological"

    def test_band_structure_shape(self):
        ssh = SSH(N=10, t1=0.5, t2=1.0)
        k, Ep, Em = ssh.band_structure(nk=100)
        assert k.shape == (100,)
        assert Ep.shape == (100,)
        assert Em.shape == (100,)

    def test_bands_symmetric(self):
        """E+ and E- must be symmetric: E+ = -E-."""
        ssh = SSH(N=10, t1=0.5, t2=1.0)
        _, Ep, Em = ssh.band_structure(nk=100)
        np.testing.assert_allclose(Ep, -Em, atol=1e-10)

    def test_is_topological_property(self):
        assert SSH(N=10, t1=0.3, t2=1.0).is_topological == True
        assert SSH(N=10, t1=1.0, t2=0.3).is_topological == False


# --- SquareLattice ----------------------------------------------------

class TestSquareLattice:

    def test_eigenvalue_count(self):
        sq = SquareLattice(Nx=4, Ny=5, t=1.0)
        E, _ = sq.solve()
        assert len(E) == 20

    def test_bandwidth(self):
        """W = 8|t| for 2D square lattice."""
        for t in [1.0, 0.5, 2.0]:
            sq = SquareLattice(Nx=6, Ny=6, t=t)
            assert np.isclose(sq.bandwidth, 8*t, atol=0.01)

    def test_band_structure_shape(self):
        sq = SquareLattice(Nx=4, Ny=4, t=1.0)
        kx, ky, Ek = sq.band_structure(nk=20)
        assert kx.shape == (20, 20)
        assert Ek.shape == (20, 20)

    def test_hamiltonian_hermitian(self):
        sq = SquareLattice(Nx=3, Ny=3, t=1.0)
        H = sq.hamiltonian()
        np.testing.assert_allclose(H, H.conj().T, atol=1e-12)


# --- Graphene ---------------------------------------------------------

class TestGraphene:

    def test_site_count(self):
        """N×N supercell has 2N² sites."""
        for N in [2, 3, 4]:
            g = Graphene(N=N, t=2.7)
            assert g.n_sites == 2*N*N

    def test_fermi_velocity(self):
        """Graphene Fermi velocity ≈ 1e6 m/s."""
        g = Graphene(N=3, t=2.7, a=2.46)
        assert 0.5e6 < g.fermi_velocity < 2.5e6

    def test_band_structure_shape(self):
        g = Graphene(N=3, t=2.7)
        kx, ky, Ep, Em = g.band_structure(nk=20)
        assert kx.shape == (20, 20)
        assert Ep.shape == (20, 20)

    def test_particle_hole_symmetry(self):
        """Graphene bands: E+ = -E-."""
        g = Graphene(N=3, t=2.7)
        _, _, Ep, Em = g.band_structure(nk=30)
        np.testing.assert_allclose(Ep, -Em, atol=1e-10)

    def test_dirac_point_near_zero(self):
        """Minimum of upper band must be near zero (Dirac point)."""
        g = Graphene(N=4, t=2.7, a=2.46)
        _, _, Ep, _ = g.band_structure(nk=60)
        assert Ep.min() < 0.5, \
            f"Dirac point not found: min(Ep)={Ep.min():.3f} eV"

    def test_k_points_keys(self):
        g = Graphene(N=3, t=2.7)
        kpts = g.k_points
        for key in ['Gamma', 'M', 'K', 'Kp']:
            assert key in kpts
            assert len(kpts[key]) == 2

    def test_gamma_point_at_origin(self):
        g = Graphene(N=3, t=2.7)
        np.testing.assert_allclose(g.k_points['Gamma'], [0, 0], atol=1e-10)

    def test_delta_shape(self):
        """Nearest-neighbor vectors must be 3×2 array."""
        g = Graphene(N=3, t=2.7)
        assert g.delta.shape == (3, 2)

    def test_hamiltonian_hermitian(self):
        g = Graphene(N=2, t=2.7)
        H = g.hamiltonian()
        np.testing.assert_allclose(H, H.conj().T, atol=1e-12)
