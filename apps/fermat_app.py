"""
ollin.apps.fermat_app
---------------------------
Interactive tkinter application for Fermat's principle.

Visualizes the Monte Carlo optimization of the optical path
in real time, and displays Snell's law verification.

Usage
-----
    python -m ollin.apps.fermat_app

or from Python:
    from ollin.apps.fermat_app import FermatApp
    FermatApp().run()

Requirements
------------
    tkinter (standard library)
    matplotlib

Original implementation: Luis E. Sánchez González (2021)
Source repository: https://github.com/Luis2501/Fisica-Computacional-1
Migrated to Ollin v1.0.0: https://github.com/Luis2501/ollin
Migrated to Ollin v2 architecture.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import Tk, Frame, Menu, Toplevel, TOP, BOTH

from ollin.systems.variational.fermat import FermatPrinciple


class FermatApp(Frame):
    """
    Tkinter GUI for Fermat's principle simulation.

    Parameters
    ----------
    parent : Tk root, optional
        Parent window. Created automatically if None.
    M : int
        Number of Monte Carlo steps. Default: 15000.
    N : int
        Number of path segments. Default: 6.
    si : tuple
        Initial point (x, y). Default: (0, 0).
    sf : tuple
        Final point (x, y). Default: (2, 1).
    n : list
        Refractive indices [n1, n2]. Default: [1.0, 1.5].
    """

    def __init__(self, parent=None, M=15000, N=6,
                 si=(0, 0), sf=(2, 1), n=None):
        if parent is None:
            parent = Tk()
        Frame.__init__(self, parent)
        self.parent = parent
        self.M, self.N = M, N
        self.si, self.sf = si, sf
        self.n = n or [1.0, 1.5]
        self._init_ui()

    def _init_ui(self):
        self.parent.title("Fermat's Principle — Ollin")
        self.parent.geometry("700x600")
        self._new_ray()
        self._build_menu()

    def _new_ray(self):
        self.ray = FermatPrinciple(n=self.n)
        self.ray.set_conditions(si=self.si, sf=self.sf, N=self.N)
        self.xi, self.yi = self.ray.x.copy(), self.ray.y_init.copy()
        self._init_canvas()

    def _init_canvas(self):
        plt.style.use("seaborn-v0_8-whitegrid")
        self.fig = plt.Figure()
        self.ax  = self.fig.gca()
        self._draw_static()
        self.ax.plot(self.ray.x, self.yi, label="Initial trajectory")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.parent)
        self.canvas.get_tk_widget().place(x=0, y=0, width=700, height=600)
        self.canvas.draw()

    def _draw_static(self):
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_xlim(self.ray.xi, self.ray.xf)
        self.ax.set_ylim(self.ray.yi, self.ray.yf)
        self.ax.axvline(self.ray.xf / 2, linestyle=":",
                        color="gray", label="Interface")

    def _clear(self):
        self.ax.clear()
        self._draw_static()
        self.canvas.draw()

    def start(self):
        """Run Monte Carlo optimization and animate."""
        self._new_ray()
        for i in range(self.M):
            self.ray.advance()
            if self.ray.changed:
                self._clear()
                self.ax.plot(self.ray.x, self.ray.y,
                             alpha=0.5, label=f"Step {i+1}")
                self.canvas.draw()
        self.xf_path = self.ray.x.copy()
        self.yf_path = self.ray.y.copy()
        self.ax.plot(self.xf_path, self.yf_path, lw=2,
                     color="red", label="Final trajectory")
        self.canvas.draw()

    def show_snell(self):
        """Display Snell's law verification in a new window."""
        win = Toplevel(self.parent)
        win.title("Snell's Law")
        fig = plt.Figure(figsize=(5, 4))
        ax  = fig.gca()
        ax.axis("off")
        n1s, n2s = self.ray.snell_law()
        err_abs = abs(n1s - n2s)
        err_rel = err_abs / abs(n1s) if n1s != 0 else float("inf")
        lines = [
            "Snell's Law",
            r"n₁·sin(θ₁) = n₂·sin(θ₂)",
            "",
            f"n₁·sin(θ₁) = {n1s:.6f}",
            f"n₂·sin(θ₂) = {n2s:.6f}",
            f"Absolute error: {err_abs:.6f}",
            f"Relative error: {err_rel:.6f}",
        ]
        for j, line in enumerate(lines):
            ax.text(0.05, 0.95 - j * 0.12, line,
                    fontsize=13, transform=ax.transAxes, va="top")
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(side=TOP, fill=BOTH, expand=1)
        canvas.draw()

    def show_final(self):
        """Show initial vs final trajectory."""
        self._clear()
        self.ax.plot(self.xi, self.yi, label="Initial trajectory",
                     linestyle="--")
        self.ax.plot(self.xf_path, self.yf_path, lw=2,
                     color="red", label="Final trajectory")
        self.ax.set_title("Fermat's Principle")
        self.ax.legend()
        self.canvas.draw()

    def _build_menu(self):
        menu = Menu(self.parent)
        menu.add_command(label="Start",       command=self.start)
        menu.add_command(label="Clear",       command=self._clear)
        menu.add_command(label="Snell's Law", command=self.show_snell)
        menu.add_command(label="Final Graph", command=self.show_final)
        menu.add_command(label="Exit",        command=self.parent.quit)
        self.parent.config(menu=menu)

    def run(self):
        """Start the application main loop."""
        self.mainloop()


if __name__ == "__main__":
    app = FermatApp()
    app.run()
