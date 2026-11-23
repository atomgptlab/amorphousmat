"""Fig. 1: AmorphMat workflow, from crystals to DFT and ALIGNN-FF glasses
to the ALIGNN-CSP generative model.

usage (from the project root): python scripts/fig1_workflow.py
Reads the summary JSON files in data/ (written by the other figure
scripts) and data/csp_showcase.json; writes figures/fig1_workflow.{pdf,png}.
"""

import csv
import json
import os

import numpy as np
from figstyle import (
    AFF,
    CSP,
    DATA,
    DFT,
    GREY,
    INK,
    MUTED,
    SURF,
    draw_atoms,
    plt,
    save,
    to_ase,
)
from fig6_showcase import select
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def jload(name, default=None):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else (default or {})


def nrows(name):
    return sum(1 for _ in csv.DictReader(open(os.path.join(DATA, name))))


def card(ax, x, y, w, h, color, title, lines):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.025",
            fc=SURF,
            ec=color,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.075),
            w,
            0.075,
            boxstyle="round,pad=0,rounding_size=0.025",
            fc=color,
            ec=color,
            lw=1.6,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.0375,
        title,
        ha="center",
        va="center",
        fontsize=7.6,
        color="white",
        fontweight="bold",
    )
    for k, (t, big) in enumerate(lines):
        ax.text(
            x + w / 2,
            y + h - 0.13 - k * 0.075,
            t,
            ha="center",
            va="center",
            fontsize=9.5 if big else 7.2,
            color=INK if big else MUTED,
            fontweight="bold" if big else "normal",
        )


def arrow(ax, x0, x1, y, text=None, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=12,
            color=color,
            lw=1.4,
        )
    )
    if text:
        ax.text(
            (x0 + x1) / 2,
            y + 0.03,
            text,
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=MUTED,
        )


def main():
    ds = jload("density_stats.json")
    db = jload("db_stats.json")
    cs = jload("csp_stats.json")
    show = jload("csp_showcase.json")
    n_match = nrows("sciglass_jarvis_matches.csv") + nrows(
        "sciglass_jarvis_matches_34.csv"
    )
    n_dft = ds.get("dft", {}).get("n", 0)
    n_aff_sg = ds.get("alignn_ff", {}).get("n", 0)
    n_db = db.get("n", 0)
    rdf_csp = cs.get("rdf_cos_median", {}).get("ALIGNN-CSP", 0)
    t1 = {t["batch"]: t for t in show.get("timing", [])}

    fig = plt.figure(figsize=(7.2, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, y = 0.215, 0.46, 0.5
    xs = [0.02, 0.265, 0.51, 0.755]
    card(
        ax,
        xs[0],
        y,
        w,
        h,
        GREY,
        "Crystals + experiment",
        [
            ("JARVIS-DFT crystals", False),
            ("+ SciGlass densities", False),
            (f"{n_match} matched", True),
            ("glass compositions", False),
        ],
    )
    card(
        ax,
        xs[1],
        y,
        w,
        h,
        DFT,
        "DFT melt-quench",
        [
            ("AIMD, OptB88vdW", False),
            ("6000 K → 300 K, relax", False),
            (f"{n_dft} glasses", True),
            (f"density MAE {ds.get('dft', {}).get('mae_pct', 0):.1f}%", False),
            ("vs experiment", False),
        ],
    )
    card(
        ax,
        xs[2],
        y,
        w,
        h,
        AFF,
        "ALIGNN-FF melt-quench",
        [
            ("same protocol, ML force field", False),
            (f"{n_db:,} glasses" if n_db else "database", True),
            (f"{n_aff_sg} SciGlass checks", False),
            ("g(r), CN match DFT", False),
        ],
    )
    card(
        ax,
        xs[3],
        y,
        w,
        h,
        CSP,
        "ALIGNN-CSP diffusion",
        [
            ("crystal composition (+ρ)", False),
            ("→ amorphous structure", False),
            (
                f"~{t1[1]['t_s']:.0f} s per glass" if 1 in t1 else "seconds",
                True,
            ),
            (
                (f"RDF cos {rdf_csp:.2f}" if cs else ""),
                False,
            ),
            ("on held-out glasses", False),
        ],
    )
    for k in range(3):
        arrow(ax, xs[k] + w + 0.005, xs[k + 1] - 0.005, y + h / 2)
    # bottom: example crystal -> generated glass
    g = next(
        (x for x in show.get("glasses", []) if x["jid"] == "JVASP-32"), None
    )
    if g:
        a1 = fig.add_axes([0.08, 0.02, 0.26, 0.42])
        draw_atoms(a1, to_ase(g["crystal"]))
        a1.set_title(
            f"Crystal {g['jid']} (Al$_2$O$_3$), "
            f"{g['rho_crystal']:.2f} g cm$^{{-3}}$",
            fontsize=7.5,
        )
        a2 = fig.add_axes([0.62, 0.02, 0.26, 0.42])
        best = select(g)[1]
        gl = to_ase(g["samples"][best])
        draw_atoms(a2, gl)
        a2.set_title(
            f"Generated glass, {len(gl)} atoms, "
            f"{g['rho_samples'][best]:.2f} g cm$^{{-3}}$",
            fontsize=7.5,
        )
        arrow(ax, 0.39, 0.6, 0.22, color=CSP)
        from ase.data import atomic_numbers
        from ase.data.colors import jmol_colors

        for k, e in enumerate(("Al", "O")):
            ax.scatter(
                0.455 + k * 0.06,
                0.08,
                s=40,
                color=jmol_colors[atomic_numbers[e]],
                ec=INK,
                lw=0.6,
            )
            ax.text(0.467 + k * 0.06, 0.08, e, va="center", fontsize=7)
        ax.text(
            0.495,
            0.25,
            "ALIGNN-CSP",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
            fontweight="bold",
        )
        ax.text(
            0.495,
            0.19,
            "composition only, "
            + (f"{t1[1]['t_s']:.0f} s on one GPU" if 1 in t1 else ""),
            ha="center",
            va="top",
            fontsize=6.8,
            color=MUTED,
        )
    save(fig, "fig1_workflow")


if __name__ == "__main__":
    main()
