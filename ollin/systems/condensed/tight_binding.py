"""
ollin.systems.condensed.tight_binding
---------------------------------------
General tight-binding framework.

Hierarchy:
    TightBinding (PhysicalSystem)  — general base, any lattice
        TightBinding1D             — 1D chain
        SSH                        — Su-Schrieffer-Heeger
        SquareLattice              — 2D square lattice
        Graphene                   — honeycomb lattice
"""

import numpy as np
from ollin.core.system import PhysicalSystem


class TightBinding(PhysicalSystem):
    """
    General tight-binding model for any lattice in any dimension.

    Usage:
        tb = TightBinding()
        tb.add_site([0, 0], eps=0.0)
        tb.add_site([1, 0], eps=0.5)
        tb.add_hopping(0, 1, t=-1.0)
        E, psi = tb.solve()
    """

    def __init__(self):
        self.sites    = []   # list of {'pos': array, 'eps': float}
        self.hoppings = []   # list of {'i': int, 'j': int, 't': complex}

    # --- Building the model -------------------------------------------

    def add_site(self, position, eps=0.0):
        """Add a lattice site at position with on-site energy eps."""
        self.sites.append({
            'pos': np.asarray(position, dtype=float),
            'eps': float(eps)
        })
        return len(self.sites) - 1

    def add_hopping(self, i, j, t, conjugate=True):
        """Add hopping amplitude t between sites i and j."""
        self.hoppings.append({'i': int(i), 'j': int(j), 't': complex(t)})
        if conjugate and i != j:
            self.hoppings.append({'i': int(j), 'j': int(i),
                                  't': complex(t).conjugate()})

    @property
    def n_sites(self):
        return len(self.sites)

    @property
    def positions(self):
        if not self.sites:
            return np.array([])
        return np.array([s['pos'] for s in self.sites])

    # --- Hamiltonian --------------------------------------------------

    def hamiltonian(self):
        """Build the tight-binding Hamiltonian matrix (N x N, complex)."""
        N = self.n_sites
        if N == 0:
            raise ValueError("No sites defined. Call add_site() first.")
        H = np.zeros((N, N), dtype=complex)
        for site in self.sites:
            # on-site energy already added per-site below
            pass
        for i, site in enumerate(self.sites):
            H[i, i] = site['eps']
        for hop in self.hoppings:
            i, j, t = hop['i'], hop['j'], hop['t']
            if i >= N or j >= N:
                raise IndexError(
                    f"Hopping index ({i},{j}) out of range for {N} sites.")
            H[i, j] += t
        return H

    def solve(self):
        """
        Diagonalize the Hamiltonian.

        Returns
        -------
        E   : np.ndarray (N,)   — eigenvalues, ascending
        psi : np.ndarray (N,N)  — eigenvectors, psi[:,n] is state n
        """
        from scipy.linalg import eigh
        H = self.hamiltonian()
        # eigh requires Hermitian matrix
        if not np.allclose(H, H.conj().T, atol=1e-10):
            raise ValueError("Hamiltonian is not Hermitian.")
        E, psi = eigh(H)
        return E, psi

    def dos(self, n_points=500, sigma=0.05):
        """
        Density of states via Gaussian broadening.

        Returns E_grid, dos arrays.
        """
        E, _ = self.solve()
        E_grid = np.linspace(E.min() - 4*sigma, E.max() + 4*sigma, n_points)
        dos = np.zeros(n_points)
        for e in E:
            dos += np.exp(-0.5 * ((E_grid - e) / sigma)**2)
        dos /= (sigma * np.sqrt(2*np.pi) * self.n_sites)
        return E_grid, dos


# --- 1D Chain ---------------------------------------------------------

class TightBinding1D(TightBinding):
    """
    1D tight-binding chain with nearest-neighbor hopping.

    Analytical band: E(k) = eps - 2*t*cos(k*a)

    Parameters
    ----------
    N        : number of sites
    t        : hopping amplitude (positive = bonding when negative in H)
    eps      : on-site energy
    a        : lattice constant
    periodic : periodic boundary conditions
    """

    def __init__(self, N, t=1.0, eps=0.0, a=1.0, periodic=False):
        super().__init__()
        self.t_hop    = float(t)
        self.a        = float(a)
        self.periodic = periodic
        self._N       = N

        for i in range(N):
            self.add_site([i * a], eps=eps)
        for i in range(N - 1):
            self.add_hopping(i, i + 1, t=-t)
        if periodic and N > 2:
            self.add_hopping(N - 1, 0, t=-t)

    def band_structure(self, nk=300):
        """Analytical E(k) in the first Brillouin zone."""
        eps = self.sites[0]['eps']
        k   = np.linspace(-np.pi / self.a, np.pi / self.a, nk)
        E_k = eps - 2 * self.t_hop * np.cos(k * self.a)
        return k, E_k

    @property
    def bandwidth(self):
        """W = 4|t|"""
        return 4 * abs(self.t_hop)

    @property
    def band_edges(self):
        """(E_min, E_max) of the band."""
        eps = self.sites[0]['eps']
        return eps - 2*self.t_hop, eps + 2*self.t_hop


# --- SSH model --------------------------------------------------------

class SSH(TightBinding):
    """
    Su-Schrieffer-Heeger model (simplest topological insulator).

    Chain of 2N sites with alternating hoppings t1 (intracell)
    and t2 (intercell). Open boundary conditions.

    Phases:
        t1 < t2  →  topological  (W = 1, edge states at E ≈ 0)
        t1 > t2  →  trivial      (W = 0, no edge states)
        t1 = t2  →  critical     (gap closes)

    Parameters
    ----------
    N  : number of unit cells (total sites = 2N)
    t1 : intracell hopping
    t2 : intercell hopping
    """

    def __init__(self, N, t1=1.0, t2=1.0):
        super().__init__()
        self.t1      = float(t1)
        self.t2      = float(t2)
        self.N_cells = int(N)
        L = 2 * N

        for i in range(L):
            self.add_site([0.5 * i])

        # Intracell: sites 0-1, 2-3, 4-5, ...
        for i in range(0, L - 1, 2):
            self.add_hopping(i, i + 1, t=-t1)

        # Intercell: sites 1-2, 3-4, 5-6, ...
        for i in range(1, L - 2, 2):
            self.add_hopping(i, i + 1, t=-t2)

    def band_structure(self, nk=300):
        """
        Bulk band structure E±(k).

        Returns k, E_plus, E_minus.
        """
        k = np.linspace(-np.pi, np.pi, nk)
        d = np.sqrt(self.t1**2 + self.t2**2
                    + 2*self.t1*self.t2*np.cos(k))
        return k, d, -d

    @property
    def winding_number(self):
        """Topological winding number W (0, 1, or None at criticality)."""
        if self.t1 < self.t2:
            return 1
        elif self.t1 > self.t2:
            return 0
        return None

    @property
    def is_topological(self):
        return self.t1 < self.t2

    @property
    def gap(self):
        """Energy gap = 2|t1 - t2|."""
        return 2.0 * abs(self.t1 - self.t2)

    def edge_states(self, tol=0.05):
        """
        Return in-gap edge states with |E| < tol.

        Returns E_edge, psi_edge.
        """
        E, psi = self.solve()
        mask = np.abs(E) < tol
        return E[mask], psi[:, mask]


# --- 2D Square Lattice ------------------------------------------------

class SquareLattice(TightBinding):
    """
    2D tight-binding model on a square lattice (open boundaries).

    Analytical band: E(kx,ky) = eps - 2t(cos(kx*a) + cos(ky*a))

    Parameters
    ----------
    Nx, Ny : dimensions (Nx*Ny total sites)
    t      : nearest-neighbor hopping
    eps    : on-site energy
    a      : lattice constant
    """

    def __init__(self, Nx, Ny, t=1.0, eps=0.0, a=1.0):
        super().__init__()
        self.Nx    = int(Nx)
        self.Ny    = int(Ny)
        self.t_hop = float(t)
        self.a     = float(a)

        for ix in range(Nx):
            for iy in range(Ny):
                self.add_site([ix * a, iy * a], eps=eps)

        def idx(ix, iy):
            return ix * Ny + iy

        for ix in range(Nx):
            for iy in range(Ny):
                if ix < Nx - 1:
                    self.add_hopping(idx(ix, iy), idx(ix+1, iy), t=-t)
                if iy < Ny - 1:
                    self.add_hopping(idx(ix, iy), idx(ix, iy+1), t=-t)

    def band_structure(self, nk=60):
        """Analytical 2D band structure E(kx, ky)."""
        eps = self.sites[0]['eps']
        k   = np.linspace(-np.pi / self.a, np.pi / self.a, nk)
        kx, ky = np.meshgrid(k, k)
        E_k = eps - 2*self.t_hop*(np.cos(kx*self.a) + np.cos(ky*self.a))
        return kx, ky, E_k

    @property
    def bandwidth(self):
        """W = 8|t|"""
        return 8 * abs(self.t_hop)


# --- Graphene ---------------------------------------------------------

class Graphene(TightBinding):
    """
    Tight-binding model of graphene (honeycomb lattice).

    Nearest-neighbor hopping t ≈ 2.7 eV (graphene).
    Builds an N×N supercell of unit cells.

    Parameters
    ----------
    N : number of unit cells per direction
    t : hopping [eV]
    a : lattice constant [Angstrom]
    """

    def __init__(self, N=3, t=2.7, a=2.46):
        super().__init__()
        self.t_hop   = float(t)
        self.a       = float(a)
        self.N_cells = int(N)

        # --- Standard graphene geometry ---
        # Primitive lattice vectors (zigzag orientation)
        a1 = a * np.array([np.sqrt(3)/2,  0.5])
        a2 = a * np.array([np.sqrt(3)/2, -0.5])

        # B site relative to A: tau_B = (a1 + a2)/3
        tau_B = (a1 + a2) / 3.0

        # Nearest-neighbor vectors A→B
        #   same cell:      delta1 = tau_B
        #   neighbor -a1:   delta2 = tau_B - a1
        #   neighbor -a2:   delta3 = tau_B - a2
        self.delta = np.array([
            tau_B,
            tau_B - a1,
            tau_B - a2,
        ])

        # Reciprocal lattice vectors (for k_points)
        # Using 2D cross product: area = a1x*a2y - a1y*a2x
        area = a1[0]*a2[1] - a1[1]*a2[0]
        self._b1 = 2*np.pi * np.array([ a2[1], -a2[0]]) / area
        self._b2 = 2*np.pi * np.array([-a1[1],  a1[0]]) / area

        # Store lattice vectors for position calculation
        self._a1 = a1
        self._a2 = a2
        self._tau_B = tau_B

        # --- Build N×N supercell with periodic boundary conditions ---
        def site_idx(i, j, sub):
            return 2*(i*N + j) + sub

        for i in range(N):
            for j in range(N):
                pos_A = i*a1 + j*a2
                pos_B = pos_A + tau_B
                self.add_site(pos_A, eps=0.0)   # A: even index
                self.add_site(pos_B, eps=0.0)   # B: odd index

        # Nearest-neighbor hoppings: A(i,j) connects to B in:
        #   same cell (0,0), neighbor (-a1) → (i-1,j), neighbor (-a2) → (i,j-1)
        nb_offsets = [(0, 0), (-1, 0), (0, -1)]
        for i in range(N):
            for j in range(N):
                iA = site_idx(i, j, 0)
                for di, dj in nb_offsets:
                    ni = (i + di) % N
                    nj = (j + dj) % N
                    iB = site_idx(ni, nj, 1)
                    self.add_hopping(iA, iB, t=-t)

    def band_structure(self, nk=60):
        """
        Analytical 2D band structure E±(kx, ky).

        Returns kx, ky, E_plus, E_minus.
        """
        a = self.a
        b = 4*np.pi / (np.sqrt(3) * a)
        k = np.linspace(-b/2, b/2, nk)
        kx, ky = np.meshgrid(k, k)
        fk = sum(np.exp(1j*(kx*d[0] + ky*d[1])) for d in self.delta)
        E  = self.t_hop * np.abs(fk)
        return kx, ky, E, -E

    @property
    def fermi_velocity(self):
        """v_F = 3ta/(2ℏ) in m/s."""
        hbar = 1.054571817e-34
        return 3*(self.t_hop*1.602176634e-19)*(self.a*1e-10)/(2*hbar)

    @property
    def k_points(self):
        """High-symmetry points Γ, M, K, K' in the hexagonal BZ."""
        b1, b2 = self._b1, self._b2
        return {
            'Gamma': np.array([0.0, 0.0]),
            'M':     b1 / 2.0,
            'K':     (2*b1 + b2) / 3.0,
            'Kp':    (b1 + 2*b2) / 3.0,
        }

    def dirac_cone(self, nk=60, radius=0.5):
        """
        Band structure in the vicinity of the K point.

        Computes E±(k) on a square grid of side 2*radius centered
        at the K point. Returns momentum offsets δkx, δky from K.

        Parameters
        ----------
        nk     : int   — number of k-points per dimension
        radius : float — half-width of the grid in 1/Angstrom

        Returns
        -------
        dkx, dky : np.ndarray (nk, nk) — momentum offset from K
        E_plus   : np.ndarray (nk, nk) — conduction band
        E_minus  : np.ndarray (nk, nk) — valence band
        """
        K = self.k_points['K']
        dk = np.linspace(-radius, radius, nk)
        dkx, dky = np.meshgrid(dk, dk)
        kx = K[0] + dkx
        ky = K[1] + dky
        fk = sum(np.exp(1j*(kx*d[0] + ky*d[1])) for d in self.delta)
        E  = self.t_hop * np.abs(fk)
        return dkx, dky, E, -E

