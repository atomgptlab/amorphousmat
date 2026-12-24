"""Fig. 6: crystal-to-glass generation with ALIGNN-Inverse, diversity and cost.

usage (from the project root): python scripts/fig6_showcase.py
Reads data/csp_showcase.json (scripts/csp_showcase.py) and
data/amorphmat_db.csv.gz; writes figures/fig6_showcase.{pdf,png}.
"""

import csv
import gzip
import json
import os

import numpy as np
from ase.data import atomic_numbers
from ase.data.colors import jmol_colors
from figstyle import (
    AFF,
    CSP,
    DATA,
    GREY,
    INK,
    MUTED,
    SURF,
    clean,
    draw_atoms,
    label,
    plt,
    save,
    to_ase,
)

PRETTY = {
    "Al2O3": r"Al$_2$O$_3$",
    "SiO2": r"SiO$_2$",
    "As2Se3": r"As$_2$Se$_3$",
    "Na2Si2O5": r"Na$_2$Si$_2$O$_5$",
}


def pretty(f):
    return PRETTY.get(f, f)


def dmin(at):
    from ase.neighborlist import neighbor_list

    d = neighbor_list("d", at, 3.0)
    return float(d.min()) if len(d) else 3.0


def select(g, dmin_ok=1.4, window=(0.6, 1.6)):
    """Valid samples (density within window x median) and the best one.

    Best: no contact shorter than dmin_ok (A) and density closest to the
    experimental value, or to the sample median if there is none.
    """
    rho = np.array(g["rho_samples"])
    med = np.median(rho)
    valid = [
        i for i, r in enumerate(rho) if window[0] * med < r < window[1] * med
    ]
    ok = [i for i in valid if dmin(to_ase(g["samples"][i])) >= dmin_ok]
    target = g["rho_exp"] or float(np.median(rho[valid]))
    best = min(ok or valid, key=lambda i: abs(rho[i] - target))
    return valid, best


def aff_times():
    out = {"gpu": [], "cpu": []}
    with gzip.open(os.path.join(DATA, "amorphmat_db.csv.gz"), "rt") as fh:
        for r in csv.DictReader(fh):
            try:
                out[r["device"]].append(float(r["wall_s"]))
            except (KeyError, ValueError):
                pass
    return {k: float(np.median(v)) for k, v in out.items() if v}


def main():
    S = json.load(open(os.path.join(DATA, "csp_showcase.json")))
    G = S["glasses"]
    fig = plt.figure(figsize=(7.2, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(3, len(G), height_ratios=[1, 1, 1.25])
    # (a) crystal (top) and generated glass (bottom)
    sel = [select(g) for g in G]
    for k, g in enumerate(G):
        ax = fig.add_subplot(gs[0, k])
        n_gl = len(g["samples"][sel[k][1]]["elements"])
        draw_atoms(ax, to_ase(g["crystal"]), natoms=n_gl)
        els = sorted(
            set(g["crystal"]["elements"]), key=lambda e: atomic_numbers[e]
        )
        for m, e in enumerate(els):
            x0 = 0.5 + (m - (len(els) - 1) / 2) * 0.24
            ax.scatter(
                x0 - 0.04,
                -0.04,
                s=28,
                transform=ax.transAxes,
                color=jmol_colors[atomic_numbers[e]],
                ec=INK,
                lw=0.5,
                clip_on=False,
            )
            ax.text(
                x0, -0.04, e, transform=ax.transAxes, va="center", fontsize=7
            )
        ax.set_title(
            f"{pretty(g['formula'])}  {g['jid']}", fontsize=7.5, color=INK
        )
        if k == 0:
            ax.text(
                -0.08,
                0.5,
                "Crystal",
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=8.5,
            )
            label(ax, "a", x=-0.05)
        ax = fig.add_subplot(gs[1, k])
        best = sel[k][1]
        gl = to_ase(g["samples"][best])
        draw_atoms(ax, gl)
        ax.text(
            0.5,
            -0.06,
            f"{len(gl)} atoms, " f"{g['rho_samples'][best]:.2f} g cm$^{{-3}}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7,
            color=MUTED,
        )
        if k == 0:
            ax.text(
                -0.08,
                0.5,
                "Generated glass",
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=8.5,
            )
    sub = gs[2, :].subgridspec(1, 2, width_ratios=[1.1, 1])
    # (b) density of N samples per composition
    ax = fig.add_subplot(sub[0])
    rng = np.random.default_rng(0)
    nrej = 0
    for k, g in enumerate(G):
        valid, best = sel[k]
        v = np.array(g["rho_samples"])[valid]
        nrej += len(g["rho_samples"]) - len(valid)
        ax.scatter(
            k + rng.uniform(-0.12, 0.12, len(v)),
            v,
            s=12,
            color=CSP,
            alpha=0.55,
            edgecolor="none",
            zorder=3,
        )
        ax.scatter(
            k,
            g["rho_samples"][best],
            s=40,
            color=CSP,
            edgecolor=INK,
            lw=1,
            zorder=4,
        )
        ax.scatter(
            k + 0.3, g["rho_crystal"], marker="D", s=22, color=GREY, zorder=3
        )
        if g["rho_exp"]:
            ax.scatter(
                k + 0.3, g["rho_exp"], marker="*", s=70, color=INK, zorder=4
            )
    ax.scatter(
        [],
        [],
        s=12,
        color=CSP,
        alpha=0.55,
        label=f"Generated ({len(G[0]['rho_samples'])} per glass)",
    )
    ax.scatter(
        [], [], s=40, color=CSP, edgecolor=INK, lw=1, label="Shown in (a)"
    )
    ax.scatter([], [], marker="D", s=22, color=GREY, label="Crystal")
    ax.scatter(
        [], [], marker="*", s=70, color=INK, label="Experiment (SciGlass)"
    )
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels([pretty(g["formula"]) for g in G])
    ax.set_xlim(-0.5, len(G) - 0.4)
    ax.set_ylabel(r"Density (g cm$^{-3}$)")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_title("Composition-only sampling", loc="left")
    clean(ax)
    ax.grid(axis="x", visible=False)
    label(ax, "b")
    # (c) wall time per structure
    ax = fig.add_subplot(sub[1])
    t = aff_times()
    tm = {x["batch"]: x for x in S["timing"]}
    bars = []
    if "cpu" in t:
        bars.append(("ALIGNN-FF melt-quench\n(1 CPU worker)", t["cpu"], AFF))
    if "gpu" in t:
        bars.append(("ALIGNN-FF melt-quench\n(shared GPU)", t["gpu"], AFF))
    bars.append(("ALIGNN-Inverse\n(1 GPU)", tm[1]["t_s"], CSP))
    y = np.arange(len(bars))[::-1]
    ax.barh(
        y,
        [b[1] for b in bars],
        color=[b[2] for b in bars],
        height=0.6,
        ec=SURF,
    )
    for yi, b in zip(y, bars):
        s = b[1]
        txt = (
            f"{s / 3600:.1f} h"
            if s > 3600
            else f"{s / 60:.0f} min" if s > 120 else f"{s:.1f} s"
        )
        ax.text(s * 1.25, yi, txt, va="center", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1, max(b[1] for b in bars) * 20)
    ax.set_yticks(y)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.8)
    ax.set_xlabel("Wall time per glass (s)")
    ax.set_title("Cost per amorphous structure", loc="left")
    clean(ax)
    ax.grid(axis="y", visible=False)
    label(ax, "c")
    save(fig, "fig6_showcase")
    print(
        dict(
            aff=t,
            csp=S["timing"],
            device=S.get("device"),
            rejected=nrej,
            best=[
                (g["formula"], g["rho_samples"][b])
                for g, (_, b) in zip(G, sel)
            ],
        )
    )


if __name__ == "__main__":
    main()
