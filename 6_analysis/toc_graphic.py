"""TOC graphic for J. Phys. Chem. Lett. (2 x 2 in, the achemso jpclcd box).

usage (from the project root): python scripts/toc_graphic.py
Reads data/csp_showcase.json; writes figures/toc.{pdf,png}.
"""

import json
import os

from fig6_showcase import select
from figstyle import AFF, CSP, DATA, DFT, INK, MUTED, draw_atoms, plt, save
from figstyle import to_ase
from matplotlib.patches import FancyArrowPatch


def main():
    show = json.load(open(os.path.join(DATA, "csp_showcase.json")))
    g = next(x for x in show["glasses"] if x["jid"] == "JVASP-97820")
    fig = plt.figure(figsize=(2.0, 2.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    a1 = fig.add_axes([0.0, 0.50, 0.44, 0.42])
    gl = to_ase(g["samples"][select(g)[1]])
    draw_atoms(a1, to_ase(g["crystal"]), natoms=len(gl))
    a2 = fig.add_axes([0.56, 0.50, 0.44, 0.42])
    draw_atoms(a2, gl)
    ax.text(0.22, 0.95, "Crystal", ha="center", fontsize=7, color=INK)
    ax.text(0.78, 0.95, "Glass", ha="center", fontsize=7, color=INK)
    rows = (
        (0.40, DFT, "DFT melt-quench", "110 glasses vs expt."),
        (0.245, AFF, "ALIGNN-FF", "202,741 glasses"),
        (0.09, CSP, "Generative model", "~50 s per glass"),
    )
    for y, c, t, sub in rows:
        ax.add_patch(
            FancyArrowPatch(
                (0.05, y),
                (0.95, y),
                arrowstyle="-|>",
                mutation_scale=8,
                color=c,
                lw=1.4,
            )
        )
        ax.text(
            0.5,
            y + 0.025,
            t,
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=INK,
            fontweight="bold",
        )
        ax.text(
            0.5,
            y - 0.025,
            sub,
            ha="center",
            va="top",
            fontsize=5.4,
            color=MUTED,
        )
    save(fig, "toc")


if __name__ == "__main__":
    main()
