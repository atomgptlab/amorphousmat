"""Fig. 4: overview of the AmorphMat ALIGNN-FF glass database.

usage (from the project root): python scripts/fig4_database.py
Reads data/amorphmat_db.csv.gz (scripts/collect_results.py); writes
figures/fig4_database.{pdf,png} and data/db_stats.json.
"""

import csv
import gzip
import json
import os
import re
from collections import Counter

import numpy as np
from figstyle import (
    DATA,
    DFT,
    INK,
    MUTED,
    SEQ,
    SURF,
    clean,
    label,
    plt,
    save,
    seq_cmap,
)
from matplotlib.colors import LogNorm

PT = """H . . . . . . . . . . . . . . . . He
Li Be . . . . . . . . . . B C N O F Ne
Na Mg . . . . . . . . . . Al Si P S Cl Ar
K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
Fr Ra Ac Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
. . . Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu .
. . . Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr ."""
# parent databases: steps of one hue (categorical hues mean methods here)
SOURCES = [
    ("jarvis", "JARVIS-DFT", SEQ[5]),
    ("alex_hull", "Alex-hull", SEQ[3]),
    ("oqmd_hull", "OQMD", SEQ[1]),
]


def load():
    rows = []
    with gzip.open(os.path.join(DATA, "amorphmat_db.csv.gz"), "rt") as fh:
        for r in csv.DictReader(fh):
            try:
                rc, rg = float(r["rho_crystal"]), float(r["rho_relaxed"])
            except ValueError:
                continue
            if not (0.1 < rg < 30 and r["formula"]):
                continue
            rows.append(
                dict(
                    src=r["source"],
                    formula=r["formula"],
                    nelem=int(r["nelem"]),
                    natoms=int(r["natoms"]),
                    rc=rc,
                    rg=rg,
                    wall=float(r["wall_s"] or 0),
                    dev=r["device"],
                )
            )
    return rows


def periodic(ax, counts):
    cmap = seq_cmap()
    norm = LogNorm(
        vmin=max(1, min(v for v in counts.values() if v)),
        vmax=max(counts.values()),
    )
    for i, line in enumerate(PT.split("\n")):
        y = i + (0.4 if i >= 7 else 0)
        for j, e in enumerate(line.split()):
            if e == ".":
                continue
            n = counts.get(e, 0)
            fc = cmap(norm(n)) if n else "#f3f2ef"
            ax.add_patch(
                plt.Rectangle((j, -y), 0.92, -0.92, fc=fc, ec=SURF, lw=0.6)
            )
            dark = n and norm(n) > 0.3
            ax.text(
                j + 0.46,
                -y - 0.46,
                e,
                ha="center",
                va="center",
                fontsize=5.6,
                color="white" if dark else (INK if n else "#b0afa9"),
            )
    ax.set_xlim(-0.1, 18)
    ax.set_ylim(-9.5, 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = plt.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.02,
        aspect=40,
        shrink=0.6,
    )
    cb.set_label("Glasses containing element", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)


def main():
    rows = load()
    n = len(rows)
    by = Counter(r["src"] for r in rows)
    counts = Counter()
    for r in rows:
        counts.update(set(re.findall(r"[A-Z][a-z]?", r["formula"])))
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    # (a) element coverage
    ax = fig.add_subplot(gs[0, :2])
    periodic(ax, counts)
    ax.set_title(
        f"Element coverage ({n:,} glasses, {len(counts)} " "elements)",
        loc="left",
    )
    label(ax, "a", x=0.0, y=1.0)
    # (b) composition complexity and source
    ax = fig.add_subplot(gs[0, 2])
    ks = list(range(1, 7))
    bottom = np.zeros(len(ks))
    for src, name, c in SOURCES:
        if not by[src]:
            continue
        v = np.array(
            [
                sum(
                    1
                    for r in rows
                    if r["src"] == src and min(r["nelem"], 6) == k
                )
                for k in ks
            ]
        )
        ax.bar(
            ks,
            v,
            bottom=bottom,
            color=c,
            width=0.75,
            ec=SURF,
            lw=1,
            label=f"{name}\n({by[src]:,})",
        )
        bottom += v
    ax.set_xticks(ks)
    ax.set_xticklabels(["1", "2", "3", "4", "5", "6+"])
    ax.set_xlabel("Elements per glass")
    ax.set_ylabel("Glasses")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.02, 0.9),
        fontsize=6.5,
        title="Parent crystal",
        title_fontsize=6.5,
        alignment="left",
    )
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.set_title("Chemical complexity", loc="left")
    clean(ax)
    ax.grid(axis="x", visible=False)
    label(ax, "b")
    # (c) glass vs crystal density
    ax = fig.add_subplot(gs[1, 0])
    rc = np.array([r["rc"] for r in rows])
    rg = np.array([r["rg"] for r in rows])
    hi = np.percentile(np.r_[rc, rg], 99.8)
    hb = ax.hexbin(
        rc,
        rg,
        gridsize=55,
        extent=(0, hi, 0, hi),
        bins="log",
        cmap=seq_cmap(),
        mincnt=1,
        lw=0,
    )
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(r"Crystal density (g cm$^{-3}$)")
    ax.set_ylabel(r"Glass density (g cm$^{-3}$)")
    ax.set_title("Glass vs parent crystal", loc="left")
    cax = ax.inset_axes([0.62, 0.08, 0.04, 0.38])
    cb = plt.colorbar(hb, cax=cax)
    cb.set_label("Glasses per bin", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    clean(ax)
    label(ax, "c")
    # (d) density change on amorphization
    ax = fig.add_subplot(gs[1, 1])
    dv = rg - rc  # g/cm3
    bins = np.linspace(-2.0, 1.0, 61)
    ax.hist(np.clip(dv, -2.0, 1.0), bins, color=DFT, ec=SURF, lw=0.3)
    med = float(np.median(dv))
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(med, color=INK, lw=1.2, ls="--")
    ax.text(
        med - 0.05,
        ax.get_ylim()[1] * 0.92,
        f"median {med:+.2f} g cm$^{{-3}}$",
        ha="right",
        fontsize=7,
        color=INK,
    )
    ax.set_xlabel(r"$\rho_{\rm glass}-\rho_{\rm crystal}$ (g cm$^{-3}$)")
    ax.set_ylabel("Glasses")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.set_title("Density change", loc="left")
    clean(ax)
    label(ax, "d")
    # (e) cell sizes
    ax = fig.add_subplot(gs[1, 2])
    na = np.array([r["natoms"] for r in rows])
    top = np.percentile(na, 99.9)
    ax.hist(
        np.clip(na, 0, top),
        np.arange(40, top + 8, 8),
        color=DFT,
        ec=SURF,
        lw=0.3,
    )
    ax.set_xlabel("Atoms per cell")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.set_ylabel("Glasses")
    ax.set_title("Cell size", loc="left")
    clean(ax)
    label(ax, "e")
    save(fig, "fig4_database")
    st = dict(
        n=n,
        by_source=dict(by),
        n_elements=len(counts),
        median_drho_gcc=med,
        frac_less_dense=float(np.mean(dv < 0)),
        nelem_counts={
            k: int(np.sum([min(r["nelem"], 6) == k for r in rows])) for k in ks
        },
        natoms_median=float(np.median(na)),
        natoms_max=int(na.max()),
        top_elements=counts.most_common(15),
    )
    json.dump(st, open(os.path.join(DATA, "db_stats.json"), "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
