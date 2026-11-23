"""Fig. 3: local structure of DFT vs ALIGNN-FF melt-quench glasses.

usage (from the project root): python scripts/fig3_structure.py
Reads data/struct_dft_aff.json (scripts/structure_dft_vs_aff.py); writes
figures/fig3_structure.{pdf,png} and data/struct_stats.json.
"""

import json
import os

import numpy as np
from figstyle import (
    AFF,
    DATA,
    DFT,
    GREY,
    INK,
    LIGHT,
    MUTED,
    clean,
    label,
    plt,
    save,
)

SHOW = [  # glass, (cation-anion pair, anion-anion pair), panel title
    ("CaO3Si", ("Si", "O"), ("O", "O"), r"CaSiO$_3$"),
    ("B2O3", ("B", "O"), ("O", "O"), r"B$_2$O$_3$"),
    ("BaO6P2", ("P", "O"), ("O", "O"), r"Ba(PO$_3$)$_2$"),
    ("As2S3", ("As", "S"), ("S", "S"), r"As$_2$S$_3$"),
]
ANGLES = [("CaO3Si", r"CaSiO$_3$"), ("As2S3", r"As$_2$S$_3$")]


def smooth(y, sigma=2.0):
    """Gaussian smoothing over 2-degree bins (sigma in bins)."""
    y = np.asarray(y)
    k = np.exp(-0.5 * (np.arange(-8, 9) / sigma) ** 2)
    return np.convolve(np.pad(y, 8, mode="edge"), k / k.sum(), "valid")


def pair(gr, a, b):
    return np.array(gr.get(f"{a}-{b}", gr.get(f"{b}-{a}")))


def main():
    D = json.load(open(os.path.join(DATA, "struct_dft_aff.json")))
    r, ang = np.array(D["r"]), np.array(D["angle"])
    G = {g["formula"]: g for g in D["glasses"]}
    fig = plt.figure(figsize=(7.2, 5.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
    # (a) partial g(r)
    for k, (f, p1, p2, title) in enumerate(SHOW):
        ax = fig.add_subplot(gs[0, k])
        g = G[f]
        for off, p in ((1.25, p1), (0.0, p2)):
            scale = pair(g["dft"]["gr"], *p).max()
            for src, c, ls, lw in (
                ("crystal", LIGHT, "-", 0.9),
                ("dft", DFT, "-", 1.5),
                ("aff", AFF, "--", 1.3),
            ):
                y = np.clip(pair(g[src]["gr"], *p) / scale, 0, 1.2)
                ax.plot(r, y + off, color=c, ls=ls, lw=lw)
            ax.text(
                7.8,
                off + 0.3,
                f"{p[0]}–{p[1]}",
                ha="right",
                fontsize=7.5,
                color=INK,
            )
        off = 2.0
        ax.set_xlim(0.8, 8)
        ax.set_ylim(0, 2.75)
        ax.set_yticks([])
        ax.set_xlabel(r"$r$ (Å)")
        ax.set_title(title, loc="left")
        clean(ax, grid=False)
        ax.spines["left"].set_visible(False)
        if k == 0:
            ax.set_ylabel(r"$g_{\alpha\beta}(r)$ / first-peak height")
            label(ax, "a")
            ax.plot([], [], color=DFT, lw=1.5, label="DFT")
            ax.plot([], [], color=AFF, ls="--", lw=1.3, label="ALIGNN-FF")
            ax.plot([], [], color=LIGHT, lw=0.9, label="Crystal")
            ax.legend(
                loc="upper left",
                fontsize=6.5,
                handlelength=1.6,
                bbox_to_anchor=(0, 1.02),
            )
    # (b) coordination numbers
    ax = fig.add_subplot(gs[1, 0:2])
    x, y = [], []
    for g in D["glasses"]:
        for e, v in g["dft"]["cn"].items():
            x.append(v)
            y.append(g["aff"]["cn"][e])
    x, y = np.array(x), np.array(y)
    hi = max(x.max(), y.max()) * 1.08
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1)
    ax.scatter(x, y, s=16, color=AFF, edgecolor="white", lw=0.5, zorder=3)
    mae = float(np.mean(np.abs(x - y)))
    ax.text(
        0.04,
        0.96,
        f"{len(x)} species in {len(D['glasses'])} glasses\n"
        f"MAE = {mae:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Coordination number, DFT")
    ax.set_ylabel("Coordination number, ALIGNN-FF")
    ax.set_title("Mean coordination per species", loc="left")
    clean(ax)
    label(ax, "b")
    # (c) RDF R-factor vs DFT glass
    ax = fig.add_subplot(gs[1, 2])
    ra = np.array([g["aff"]["rfac_vs_dft"] for g in D["glasses"]])
    rc = np.array([g["crystal"]["rfac_vs_dft"] for g in D["glasses"]])
    rng = np.random.default_rng(0)
    for k, (v, c, nm) in enumerate(
        ((ra, AFF, "ALIGNN-FF\nglass"), (rc, GREY, "Starting\ncrystal"))
    ):
        ax.scatter(
            k + rng.uniform(-0.15, 0.15, len(v)),
            v,
            s=10,
            color=c,
            alpha=0.8,
            edgecolor="none",
        )
        ax.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color=INK, lw=1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ALIGNN-FF\nglass", "Starting\ncrystal"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_ylabel(r"$R$ factor of $g(r)$ vs DFT glass")
    ax.set_title("RDF mismatch", loc="left")
    clean(ax)
    ax.grid(axis="x", visible=False)
    label(ax, "c")
    # (d) bond-angle distributions
    ax = fig.add_subplot(gs[1, 3])
    off = 0
    for f, title in ANGLES:
        g = G[f]
        yd, ya = smooth(g["dft"]["adf"]), smooth(g["aff"]["adf"])
        ax.plot(ang, yd + off, color=DFT, lw=1.5)
        ax.plot(ang, ya + off, color=AFF, ls="--", lw=1.3)
        ax.text(178, off + 0.15 * yd.max(), title, ha="right", fontsize=7.5)
        off += max(yd.max(), ya.max()) * 1.2
    ax.set_xlim(30, 180)
    ax.set_xticks([60, 90, 120, 150, 180])
    ax.set_yticks([])
    ax.set_xlabel("Bond angle (°)")
    ax.set_title("Bond angles", loc="left")
    clean(ax, grid=False)
    ax.spines["left"].set_visible(False)
    label(ax, "d")
    save(fig, "fig3_structure")
    st = dict(
        n_glasses=len(D["glasses"]),
        n_species=len(x),
        cn_mae=mae,
        rfac_aff_median=float(np.median(ra)),
        rfac_crystal_median=float(np.median(rc)),
        cos_aff_median=float(
            np.median([g["aff"]["cos_vs_dft"] for g in D["glasses"]])
        ),
    )
    json.dump(st, open(os.path.join(DATA, "struct_stats.json"), "w"), indent=1)
    print(st)


if __name__ == "__main__":
    main()
