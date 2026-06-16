"""
ollin.systems.stochastic
------------------------------
Stochastic systems: random number generators, random walks,
stochastic radioactive decay, and Poisson statistics.

These systems do NOT inherit from PhysicalSystem because they
are not governed by ODEs. Instead, they follow the same
correspondence principle at a higher level:

    Physical system   -> class
    Physical property -> attribute
    Physical law      -> method (advance, walk, decay)

This illustrates that the Ollin correspondence principle
is more general than ODEs: any physical system with identity,
state, and dynamics can be represented as a class.

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/yoltia/ollin
Migrated to Ollin v1 architecture.
"""

import numpy as np
from ollin.core.system import PhysicalSystem
from random import random
from math import factorial


# ---══════════════════════════
# Random number generator
# ---══════════════════════════

class LinearCongruentialGenerator(PhysicalSystem):
    """
    Linear congruential pseudo-random number generator (LCG).

    Generates numbers in [0, 1) using the recurrence:
        r_{n+1} = (a * r_n + c) mod m

    Parameters
    ----------
    r0 : int
        Seed (initial value).
    a : int
        Multiplier.
    c : int
        Increment.
    m : int
        Modulus.

    Examples
    --------
    >>> rng = LinearCongruentialGenerator(r0=1234, a=106, c=1283, m=6075)
    >>> x = rng.random(size=100)          # 1D array of 100 numbers
    >>> xy = rng.random(size=(400, 2))    # 400x2 matrix
    """

    def __init__(self, r0, a, c, m):
        self.r0 = r0
        self.a  = a
        self.c  = c
        self.m  = m

    def _next(self):
        """Advance generator by one step."""
        self.r0 = (self.a * self.r0 + self.c) % self.m
        return self.r0 / self.m

    def random(self, size=1):
        """
        Generate pseudo-random numbers in [0, 1).

        Parameters
        ----------
        size : int or tuple
            Number of random numbers, or shape of output array.

        Returns
        -------
        r : float, np.ndarray
            Random numbers in [0, 1).
        """
        if size == 1:
            return self._next()

        if isinstance(size, int):
            return np.array([self._next() for _ in range(size)])

        if isinstance(size, (tuple, list)):
            result = np.zeros(size)
            it = np.nditer(result, flags=['multi_index'])
            while not it.finished:
                result[it.multi_index] = self._next()
                it.iternext()
            return result

        raise ValueError(f"size must be int or tuple, got {type(size)}")


# ---══════════════════════════
# Random walks
# ---══════════════════════════

class RandomWalk1D(PhysicalSystem):
    """
    One-dimensional random walk.

    At each step, the walker moves +1 (with probability p)
    or -1 (with probability 1-p).

    Parameters
    ----------
    p : float
        Probability of stepping right (+1). Default: 0.5.
    N : int
        Number of steps per walk.

    Examples
    --------
    >>> walker = RandomWalk1D(p=0.5, N=100)
    >>> x = walker.walk()                    # single walk
    >>> walks = walker.multiple_walks(50)    # 50 walks, shape (50, N)
    >>> msd = walker.mean_squared_displacement(100)
    """

    def __init__(self, p=0.5, N=100):
        self.p = p
        self.N = N

    def walk(self):
        """
        Perform one random walk.

        Returns
        -------
        x : np.ndarray, shape (N,)
            Position at each step.
        """
        steps = np.where(np.random.random(self.N) < self.p, 1, -1)
        return np.cumsum(np.insert(steps, 0, 0))[:-1]

    def multiple_walks(self, M):
        """
        Perform M independent random walks.

        Parameters
        ----------
        M : int
            Number of walkers.

        Returns
        -------
        walks : np.ndarray, shape (M, N)
            Each row is one walk.
        """
        return np.array([self.walk() for _ in range(M)])

    def mean_squared_displacement(self, M):
        """
        Compute <x²(t)> averaged over M walkers.

        Parameters
        ----------
        M : int
            Number of walkers.

        Returns
        -------
        msd : np.ndarray, shape (N,)
            Mean squared displacement at each step.
        """
        walks = self.multiple_walks(M)
        return np.mean(walks**2, axis=0)


class RandomWalk2D(PhysicalSystem):
    """
    Two-dimensional random walk.

    At each step the walker moves in one of four directions
    (±x, ±y) with equal probability.

    Parameters
    ----------
    p : float
        Probability of moving in +x direction. Default: 0.5.
    N : int
        Number of steps per walk.

    Examples
    --------
    >>> walker = RandomWalk2D(p=0.5, N=50)
    >>> x, y = walker.walk()
    >>> walks = walker.multiple_walks(10)   # shape (10, N, 2)
    """

    def __init__(self, p=0.5, N=50):
        self.p = p
        self.N = N

    def walk(self):
        """
        Perform one 2D random walk.

        Returns
        -------
        x, y : np.ndarray, shape (N,)
            x and y positions at each step.
        """
        angles = np.random.choice([0, np.pi/2, np.pi, 3*np.pi/2],
                                   size=self.N)
        dx = np.cos(angles)
        dy = np.sin(angles)
        x = np.cumsum(np.insert(dx, 0, 0))[:-1]
        y = np.cumsum(np.insert(dy, 0, 0))[:-1]
        return x, y

    def multiple_walks(self, M):
        """
        Perform M independent 2D walks.

        Returns
        -------
        walks : np.ndarray, shape (M, N, 2)
        """
        return np.array([self.walk() for _ in range(M)])

    def mean_distances(self, M, quadratic=False):
        """
        Compute mean distance <r> or <r²> over M walkers.

        Parameters
        ----------
        M : int
            Number of walkers.
        quadratic : bool
            If True, return <r²>. If False, return <r>.

        Returns
        -------
        r : np.ndarray, shape (N,)
        """
        walks = self.multiple_walks(M)
        r2 = walks[:, :, 0]**2 + walks[:, :, 1]**2
        msd = np.mean(r2, axis=0)
        return msd if quadratic else np.sqrt(msd)


class SelfAvoidingWalk(PhysicalSystem):
    """
    2D self-avoiding random walk (SAW).

    The walker never revisits a previously visited site.
    Uses rejection sampling: if a proposed step leads to
    a visited site, a new direction is tried. The walk
    terminates if all neighbors are occupied (trapped).

    Parameters
    ----------
    p : float
        Step probability parameter (controls direction bias).
    N : int
        Maximum number of steps.

    Examples
    --------
    >>> saw = SelfAvoidingWalk(p=0.25, N=20)
    >>> x, y, steps_taken = saw.walk()
    """

    def __init__(self, p=0.25, N=20):
        self.p = p
        self.N = N

    def walk(self):
        """
        Perform one self-avoiding walk.

        Returns
        -------
        x, y : np.ndarray, shape (N+1,)
            Positions (including start).
        steps_taken : int
            Actual number of steps before trapping.
        """
        x = np.zeros(self.N + 1)
        y = np.zeros(self.N + 1)
        visited = {(0, 0)}
        directions = [(1,0), (-1,0), (0,1), (0,-1)]
        steps_taken = 0

        for i in range(self.N):
            np.random.shuffle(directions)
            moved = False
            for dx, dy in directions:
                nx = x[i] + dx
                ny = y[i] + dy
                if (nx, ny) not in visited:
                    x[i+1]   = nx
                    y[i+1]   = ny
                    visited.add((nx, ny))
                    moved     = True
                    steps_taken += 1
                    break
            if not moved:
                x[i+1:] = x[i]
                y[i+1:] = y[i]
                break

        return x, y, steps_taken


# ---══════════════════════════
# Stochastic radioactive decay
# ---══════════════════════════

class StochasticDecay(PhysicalSystem):
    """
    Stochastic radioactive decay simulation.

    At each time step, each nucleus decays independently
    with probability p. Unlike the ODE model in
    systems.nuclear.decay, this class simulates individual
    nuclear events.

    Parameters
    ----------
    N0 : int
        Initial number of nuclei.
    t : int
        Number of time steps.
    p : float
        Decay probability per nucleus per step.

    Examples
    --------
    >>> decay = StochasticDecay(N0=10000, t=100, p=0.01)
    >>> N = decay()                      # single experiment
    >>> N_mean = decay.decay_mean(M=50)  # average over 50 experiments
    """

    def __init__(self, N0, t, p):
        self.N0 = N0
        self.t  = t
        self.p  = p

    def __call__(self):
        """
        Run one stochastic decay experiment.

        Returns
        -------
        N : np.ndarray, shape (t,)
            Number of surviving nuclei at each time step.
        """
        N0 = self.N0
        N  = np.zeros(self.t)
        N[0] = N0

        for i in range(self.t - 1):
            for _ in range(N0):
                if random() < self.p:
                    N0 -= 1
            N[i + 1] = N0

        return N

    def decay_mean(self, M):
        """
        Average decay curve over M independent experiments.

        Parameters
        ----------
        M : int
            Number of experiments.

        Returns
        -------
        N_mean : np.ndarray, shape (t,)
            Mean number of surviving nuclei.
        """
        Nt = np.zeros(self.t)
        for _ in range(M):
            Nt += self()
        return Nt / M


# ---══════════════════════════
# Poisson distribution
# ---══════════════════════════

def poisson_experiment(M, N, E):
    """
    Simulate a Poisson process by throwing darts at cells.

    Parameters
    ----------
    M : int
        Number of cells.
    N : int
        Number of darts.
    E : int
        Number of experiments.

    Returns
    -------
    n : np.ndarray
        Observed occupancies.
    P_exp : np.ndarray
        Experimental probability P(n).
    P_theory : np.ndarray
        Theoretical Poisson probability P(n; lambda).
    """
    x = np.random.randint(1, M + 1, size=(N, E))
    _, counts = np.unique(x, return_counts=True)
    n, Hn = np.unique(counts, return_counts=True)
    P_exp = Hn / M
    lam = np.mean(n)
    P_theory = np.array([
        (lam**ni / factorial(int(ni))) * np.exp(-lam)
        for ni in n
    ])
    return n, P_exp, P_theory
