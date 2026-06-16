"""
ollin.visualization.gravity
---------------------------------
Visualization utilities for gravitational systems.

Provides both matplotlib (static) and plotly (interactive)
visualizations, keeping all plotting code separate from the
physical system classes.

Functions
---------
plot_orbits_2d          : matplotlib 2D orbital plot
plot_solar_system_3d    : interactive plotly 3D solar system
plot_three_body         : matplotlib three-body trajectories
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_orbits_2d(results, labels, title="Planetary Orbits",
                   show_sun=True):
    """
    Plot 2D orbital trajectories.

    Parameters
    ----------
    results : list of (t, u) tuples
        Each from solver.solve() for a PlanetaryOrbit or EllipticalOrbit.
    labels : list of str
        Planet names.
    title : str
        Plot title.
    show_sun : bool
        Whether to plot the Sun at the origin.
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    if show_sun:
        ax.plot(0, 0, "o", color="gold", markersize=14,
                label="Sun", zorder=5)
    for (t, u), label in zip(results, labels):
        ax.plot(u[:, 0], u[:, 1], label=label, lw=1.5)
    ax.set_title(title)
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_three_body(t, u, labels=("Body 0", "Body 1"),
                    title="Three-Body Problem", show_sun=True):
    """
    Plot trajectories for a three-body simulation.

    Parameters
    ----------
    t : np.ndarray
        Time array.
    u : np.ndarray, shape (N, 8)
        State array [x0,y0,x1,y1,vx0,vy0,vx1,vy1].
    labels : tuple of str
        Names of the two planets.
    title : str
        Plot title.
    show_sun : bool
        Whether to plot the Sun at the origin.
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    if show_sun:
        ax.plot(0, 0, "o", color="gold", markersize=14,
                label="Sun", zorder=5)
    ax.plot(u[:, 0], u[:, 1], lw=1.2, label=labels[0])
    ax.plot(u[:, 2], u[:, 3], lw=1.2, label=labels[1])
    ax.set_title(title)
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def solar_system_3d(solar_system_data, results, title="Solar System"):
    """
    Interactive 3D solar system visualization using Plotly.

    Parameters
    ----------
    solar_system_data : dict
        Dictionary with planet data (from SOLAR_SYSTEM constant).
    results : dict
        {planet_name: (t, u)} from solver.solve() for each planet.
    title : str
        Figure title.

    Returns
    -------
    fig : plotly.graph_objects.Figure

    Notes
    -----
    Requires plotly to be installed: pip install plotly
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "plotly is required for 3D visualization. "
            "Install with: pip install plotly")

    data = []
    theta = np.linspace(0, 2 * np.pi, 100)
    phi   = np.linspace(0, np.pi, 100)

    def _sphere(r_center, diameter, color, name):
        d = diameter
        x = r_center + d * np.outer(np.cos(theta), np.sin(phi))
        y = d * np.outer(np.sin(theta), np.sin(phi))
        z = d * np.outer(np.ones(100), np.cos(phi))
        trace = go.Surface(x=x, y=y, z=z,
                           colorscale=[[0, color], [1, color]],
                           name=name, showscale=False)
        return trace

    # Sun
    sun_d = solar_system_data.get("Sun", {}).get("diameter", 0.134)
    data.append(_sphere(0, sun_d, "#ffff00", "Sun"))

    # Planets and orbits
    for name, info in solar_system_data.items():
        if name == "Sun":
            continue
        t, u = results[name]
        z = np.zeros(len(u[:, 0]))
        data.append(go.Scatter3d(
            x=u[:, 0], y=u[:, 1], z=z,
            name=name,
            marker=dict(size=0.1),
            line=dict(color="white", width=2)
        ))
        r = info.get("perihelion", info["radius"])
        data.append(_sphere(r, info["diameter"], info["color"], name))

    layout = go.Layout(
        title=title,
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis=dict(title="x (AU)", range=[-12, 12],
                       backgroundcolor="black", color="white",
                       gridcolor="gray"),
            yaxis=dict(title="y (AU)", range=[-12, 12],
                       backgroundcolor="black", color="white",
                       gridcolor="gray"),
            zaxis=dict(title="", range=[-2, 2],
                       backgroundcolor="black", color="white",
                       gridcolor="gray"),
        )
    )
    return go.Figure(data=data, layout=layout)
