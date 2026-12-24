"""Shared figure style: colours, fonts and helpers for all paper figures.

Colour roles are fixed across figures: DFT = blue, ALIGNN-FF = orange,
ALIGNN-Inverse (diffusion) = aqua; references and baselines are grey.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")

INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
DFT, AFF, CSP = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET, YELLOW = "#6250d6", "#eda100"
GREY, LIGHT = "#8a8984", "#c9c8c3"
# single-hue sequential ramp (light -> dark blue) for densities/heatmaps
SEQ = [
    "#e8f1fb",
    "#bcd6f4",
    "#8bb9ea",
    "#5a9ade",
    "#2a78d6",
    "#1d5aa6",
    "#123d73",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)


def clean(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def label(ax, txt, x=-0.02, y=1.02):
    ax.text(
        x,
        y,
        txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
    )


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            os.path.join(FIG, f"{name}.{ext}"), dpi=300, facecolor=SURF
        )
    print("wrote", os.path.join(FIG, name + ".{pdf,png}"))


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq", SEQ)


# Jmol-like atom colours for structure snapshots
def atom_colors(numbers):
    from ase.data.colors import jmol_colors

    return [jmol_colors[z] for z in numbers]


def to_ase(d):
    """jarvis-tools Atoms dict -> ase.Atoms."""
    import numpy as np
    from ase import Atoms

    lat = np.array(d["lattice_mat"])
    xyz = np.array(d["coords"])
    kw = (
        dict(positions=xyz)
        if d.get("cartesian")
        else dict(scaled_positions=xyz)
    )
    return Atoms(symbols=d["elements"], cell=lat, pbc=True, **kw)


def match_supercell(at, n):
    """Repeat a crystal cell to the supercell closest to n atoms whose
    lattice lengths are most nearly equal (as the glass cells are built)."""
    import itertools

    best = None
    for rep in itertools.product(range(1, 7), repeat=3):
        m = len(at) * rep[0] * rep[1] * rep[2]
        lens = at.cell.lengths() * rep
        key = (abs(m - n), lens.max() / lens.min())
        if best is None or key < best[0]:
            best = (key, rep)
    return at.repeat(best[1])


def draw_atoms(
    ax, at, nmin=40, rotation="15x,-20y,0z", scale=0.3, natoms=None
):
    """Ball model of a structure. Crystal cells are repeated to the
    supercell closest to natoms atoms if given, else to >= nmin atoms."""
    from ase.data import covalent_radii
    from ase.visualize.plot import plot_atoms

    if natoms:
        at = match_supercell(at, natoms)
    else:
        k = 1
        while len(at) * k**3 < nmin:
            k += 1
        if k > 1:
            at = at.repeat((k, k, k))
    plot_atoms(
        at,
        ax,
        rotation=rotation,
        radii=[scale * covalent_radii[z] + 0.2 for z in at.numbers],
        colors=atom_colors(at.numbers),
        show_unit_cell=2,
    )
    ax.set_axis_off()
    return at
