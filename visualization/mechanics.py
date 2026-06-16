"""
ollin.visualization.mechanics
-----------------------------------
Visualization utilities for mechanics systems.

Separated from the physics to keep PhysicalSystem classes
free of plotting dependencies.

Functions
---------
plot_pendulum_animation   : Matplotlib animation of pendulum(s)
plot_projectile           : Height vs range for projectile motion
plot_energy               : Kinetic, potential, total energy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def plot_projectile(results, labels=None, title="Projectile Motion"):
    """
    Plot height vs horizontal range for one or more projectile trajectories.

    Parameters
    ----------
    results : list of (t, u) tuples
        Each element is the output of solver.solve() for a ProjectileMotion.
    labels : list of str, optional
        Legend labels for each trajectory.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (t, u) in enumerate(results):
        x, y = u[:, 0], u[:, 2]
        label = labels[i] if labels else f"Trajectory {i+1}"
        mask = y >= 0
        ax.plot(x[mask], y[mask], label=label)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_energy(t, u, system, title="Mechanical Energy"):
    """
    Plot kinetic, potential, and total energy for a pendulum system.

    Parameters
    ----------
    t : np.ndarray
        Time array.
    u : np.ndarray, shape (N, 2)
        State array [theta, omega].
    system : SimplePendulum or subclass
        Must have an energy(u) method.
    title : str
        Plot title.
    """
    K, U, E = system.energy(u)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, K, label="Kinetic energy")
    ax.plot(t, U, label="Potential energy")
    ax.plot(t, E, label="Total energy", linestyle="--", color="black")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Energy (J)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def pendulum_animation(lengths, thetas, times, interval=1, save_path=None):
    """
    Animate one or more pendulums simultaneously.

    Parameters
    ----------
    lengths : list of float
        Pendulum lengths [m].
    thetas : list of np.ndarray
        State arrays (one per pendulum), each shape (N, 2).
    times : list of np.ndarray
        Time arrays (one per pendulum).
    interval : int
        Animation frame interval [ms].
    save_path : str or None
        If given, save animation to this path (e.g. 'pendulum.mp4').

    Returns
    -------
    ani : matplotlib.animation.FuncAnimation
    """
    fig, ax = plt.subplots(figsize=(5, 5))

    def update(i):
        ax.clear()
        for l, theta in zip(lengths, thetas):
            x = l * np.sin(theta[i, 0])
            y = -l * np.cos(theta[i, 0])
            ax.plot([0, x], [0, y], "b-", color="gray")
            ax.plot(x, y, "o", markersize=8)
        ax.set_xlim(-max(lengths) - 0.05, max(lengths) + 0.05)
        ax.set_ylim(-max(lengths) - 0.05, 0.05)
        ax.grid(True)

    N = min(len(t) for t in times)
    ani = animation.FuncAnimation(fig, update, frames=N, interval=interval)

    if save_path:
        ani.save(save_path, fps=20)

    return ani
