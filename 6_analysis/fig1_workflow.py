"""Fig. 1: AmorphMat workflow, from crystals to DFT and ALIGNN-FF glasses
to the generative models (ALIGNN-Inverse diffusion, AtomGPT-Inverse
language models).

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


def card(ax, x, y, w, h, color, title, lines, q=None):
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
    if q:
        ax.text(
            x + w / 2,
            y + 0.04,
            q,
            ha="center",
            va="center",
            fontsize=7.6,
            color=color,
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
    n_aff_sg = ds.get("alignn_ff_all", ds.get("alignn_ff", {})).get("n", 0)
    n_db = db.get("n", 0)
    cc = cs.get("ccrmsd", {})
    cc_csp = cc.get("ALIGNN-Inverse", cc.get("ALIGNN-CSP", {})).get("ccrmsd")
    cc_llm = [
        v["ccrmsd"]
        for k, v in cc.items()
        if k.startswith(("AtomGPT", "AmorphGPT"))
    ]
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
            ("JARVIS-DFT crystals (93,902)", False),
            ("+ SciGlass densities (98,824)", False),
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
            (
                f"density MAE {ds.get('dft', {}).get('mae_gcc', 0):.2f}"
                " g cm$^{-3}$",
                False,
            ),
        ],
        q="Q1",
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
        q="Q2 · Q3",
    )
    card(
        ax,
        xs[3],
        y,
        w,
        h,
        CSP,
        "Generative models",
        [
            ("ALIGNN-Inverse (diffusion)", False),
            ("AtomGPT-Inverse (LLMs)", False),
            (
                f"~{t1[1]['t_s']:.0f} s per glass" if 1 in t1 else "seconds",
                True,
            ),
            (
                (
                    f"ccRMSD {cc_csp:.2f} vs "
                    f"{min(cc_llm):.2f}–{max(cc_llm):.2f} Å"
                    if cc_csp and cc_llm
                    else ""
                ),
                False,
            ),
        ],
        q="Q4",
    )
    for k in range(3):
        arrow(ax, xs[k] + w + 0.005, xs[k + 1] - 0.005, y + h / 2)
    # bottom: one benchmark glass by the three routes (Na2Si2O5, held out
    # from generative-model training, 133 SciGlass measurements)
    jid = "JVASP-97820"
    g = next((x for x in show.get("glasses", []) if x["jid"] == jid), None)
    ref = {
        r["jid"]: r
        for r in csv.DictReader(open(os.path.join(DATA, "sciglass_dft.csv")))
    }.get(jid)
    aff = {
        r["jid"]: r
        for r in csv.DictReader(open(os.path.join(DATA, "aff_sciglass.csv")))
    }.get(jid)
    if g and ref and aff:
        from ase.data import atomic_numbers
        from ase.data.colors import jmol_colors

        rexp = float(ref["rho_exp"])
        a1 = fig.add_axes([0.03, 0.02, 0.27, 0.40])
        best = select(g)[1]
        gl = to_ase(g["samples"][best])
        cr = draw_atoms(a1, to_ase(g["crystal"]), natoms=len(gl))
        a1.set_title(
            f"Na$_2$Si$_2$O$_5$ crystal, {len(cr)} atoms\n"
            f"{g['rho_crystal']:.2f} g cm$^{{-3}}$",
            fontsize=7.5,
        )
        a2 = fig.add_axes([0.70, 0.02, 0.27, 0.40])
        draw_atoms(a2, gl)
        a2.set_title(
            f"Generated glass, {len(gl)} atoms\n"
            f"SciGlass: {rexp:.2f} g cm$^{{-3}}$",
            fontsize=7.5,
        )
        med = float(np.median(g["rho_samples"]))
        routes = (
            (0.36, DFT, "DFT melt-quench", float(ref["rho_dft"]), ""),
            (
                0.235,
                AFF,
                "ALIGNN-FF melt-quench",
                float(aff["rho_relaxed"]),
                "",
            ),
            (
                0.11,
                CSP,
                "Generative model (ALIGNN-Inverse)",
                med,
                ", median of 16",
            ),
        )
        for yy, c, t, r, extra in routes:
            arrow(ax, 0.33, 0.67, yy, color=c)
            ax.text(
                0.5,
                yy + 0.022,
                t,
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=INK,
                fontweight="bold",
            )
            ax.text(
                0.5,
                yy - 0.02,
                f"{r:.2f} g cm$^{{-3}}$ ({(r / rexp - 1) * 100:+.1f}%){extra}",
                ha="center",
                va="top",
                fontsize=6.6,
                color=MUTED,
            )
        for k, e in enumerate(("Na", "Si", "O")):
            ax.scatter(
                0.43 + k * 0.06,
                0.445,
                s=40,
                color=jmol_colors[atomic_numbers[e]],
                ec=INK,
                lw=0.6,
            )
            ax.text(0.442 + k * 0.06, 0.445, e, va="center", fontsize=7)
    save(fig, "fig1_workflow")


if __name__ == "__main__":
    main()
