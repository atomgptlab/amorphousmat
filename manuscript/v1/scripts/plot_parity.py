"""Fig. 2: glass density from DFT and ALIGNN-FF vs SciGlass experiment.

usage (from the project root): python scripts/plot_parity.py
Reads data/sciglass_dft.csv and data/aff_sciglass.csv; writes
figures/parity_density.{pdf,png} and data/density_stats.json.
"""

import csv
import json
import os
import re
import statistics as st

import numpy as np
from figstyle import AFF, DATA, DFT, GRID, INK, MUTED, clean, label, plt, save

FAMILIES = [
    "Silicate",
    "Borate",
    "Phosphate",
    "Germanate",
    "Other oxide",
    "Chalcogenide",
    "Halide",
    "Other",
]
YLO, YHI = -35, 55  # signed-error axis; points beyond are drawn at the edge


def family(formula):
    el = set(re.findall(r"[A-Z][a-z]?", formula))
    if "O" in el:
        for e, name in (
            ("Si", "Silicate"),
            ("B", "Borate"),
            ("P", "Phosphate"),
            ("Ge", "Germanate"),
        ):
            if e in el:
                return name
        return "Other oxide"
    if el & {"S", "Se", "Te"}:
        return "Chalcogenide"
    if el & {"F", "Cl", "Br", "I"}:
        return "Halide"
    return "Other"


def load(name, key):
    out = []
    for r in csv.DictReader(open(os.path.join(DATA, name))):
        e = float(r["rho_exp"])
        out.append(
            dict(
                exp=e,
                calc=float(r[key]),
                lo=e - float(r["rho_q1"]),
                hi=float(r["rho_q3"]) - e,
                formula=r["formula"],
                err=(float(r[key]) / e - 1) * 100,
            )
        )
    return out


def stats(pts):
    err = [p["err"] for p in pts]
    ae = [abs(v) for v in err]
    x = [p["exp"] for p in pts]
    y = [p["calc"] for p in pts]
    return dict(
        n=len(pts),
        mae_pct=st.mean(ae),
        median_ae_pct=st.median(ae),
        mean_signed_pct=st.mean(err),
        within5=sum(v <= 5 for v in ae),
        within10=sum(v <= 10 for v in ae),
        pearson_r=float(np.corrcoef(x, y)[0, 1]),
    )


def parity(ax, pts, color, title, lo, hi):
    ax.fill_between(
        [lo, hi],
        [lo * 0.9, hi * 0.9],
        [lo * 1.1, hi * 1.1],
        color=GRID,
        alpha=0.6,
        lw=0,
        zorder=0,
    )
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1)
    x = [p["exp"] for p in pts]
    y = [p["calc"] for p in pts]
    ax.errorbar(
        x,
        y,
        xerr=[[p["lo"] for p in pts], [p["hi"] for p in pts]],
        fmt="none",
        ecolor=color,
        alpha=0.35,
        lw=0.7,
        zorder=2,
    )
    s = 26 if len(pts) < 100 else 14
    ax.scatter(x, y, s=s, color=color, edgecolor="white", lw=0.6, zorder=3)
    S = stats(pts)
    ax.text(
        0.04,
        0.96,
        f"N = {S['n']}\nMAE = {S['mae_pct']:.1f}%\n"
        f"Mean signed = {S['mean_signed_pct']:+.1f}%\n"
        f"Within ±5%: {S['within5']}/{S['n']}\n"
        f"r = {S['pearson_r']:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        color=INK,
    )
    ax.text(
        hi * 0.985,
        hi * 0.985 * 0.9,
        "±10%",
        ha="right",
        va="top",
        fontsize=7,
        color=MUTED,
    )
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Experimental density (g cm$^{-3}$)")
    clean(ax)
    return S


def by_family(ax, dft, aff):
    fams = [
        f
        for f in FAMILIES
        if any(family(p["formula"]) == f for p in dft + aff)
    ]
    rng = np.random.default_rng(0)
    ax.axhspan(-10, 10, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    for k, f in enumerate(fams):
        for off, pts, c in ((-0.18, dft, DFT), (0.18, aff, AFF)):
            e = [p["err"] for p in pts if family(p["formula"]) == f]
            if not e:
                continue
            x = k + off + rng.uniform(-0.09, 0.09, len(e))
            ec = np.clip(e, YLO, YHI)
            out = (np.array(e) > YHI) | (np.array(e) < YLO)
            ax.scatter(
                x[~out],
                ec[~out],
                s=9,
                color=c,
                alpha=0.75,
                edgecolor="none",
                zorder=2,
            )
            for xi, ei, vi in zip(x[out], ec[out], np.array(e)[out]):
                ax.scatter(
                    xi,
                    ei,
                    s=22,
                    color=c,
                    marker="^" if vi > 0 else "v",
                    zorder=2,
                    clip_on=False,
                )
                ax.text(
                    xi + 0.08,
                    ei,
                    f"{vi:+.0f}%",
                    fontsize=6.5,
                    color=MUTED,
                    va="center",
                    ha="left",
                )
            m = np.median(e)
            ax.plot(
                [k + off - 0.14, k + off + 0.14],
                [m, m],
                color=INK,
                lw=1.6,
                zorder=3,
                solid_capstyle="round",
            )
        nd = sum(family(p["formula"]) == f for p in dft)
        na = sum(family(p["formula"]) == f for p in aff)
        ax.text(
            k,
            -0.12,
            f"{nd} / {na}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6.5,
            color=MUTED,
        )
    ax.set_ylim(YLO, YHI)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams)
    ax.set_xlim(-0.6, len(fams) - 0.4)
    ax.set_ylabel("Density error vs experiment (%)")
    ax.text(
        -0.6,
        -0.12,
        "N DFT / ALIGNN-FF",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )
    ax.scatter([], [], s=12, color=DFT, label="DFT")
    ax.scatter([], [], s=12, color=AFF, label="ALIGNN-FF")
    ax.plot([], [], color=INK, lw=1.6, label="Median")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("Signed error by glass family", loc="left", color=INK)
    clean(ax)
    ax.grid(axis="x", visible=False)


def main():
    dft = load("sciglass_dft.csv", "rho_dft")
    aff = load("aff_sciglass.csv", "rho_relaxed")
    allv = [v for p in dft + aff for v in (p["exp"], p["calc"])]
    lo, hi = 0.9 * min(allv), 1.05 * max(allv)
    fig = plt.figure(figsize=(7.2, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85])
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    )
    s1 = parity(a, dft, DFT, "DFT (OptB88vdW)", lo, hi)
    s2 = parity(b, aff, AFF, "ALIGNN-FF (MatPES-PBE)", lo, hi)
    a.set_ylabel(r"Computed density (g cm$^{-3}$)")
    by_family(c, dft, aff)
    for ax, t in zip((a, b, c), "abc"):
        label(ax, t)
    save(fig, "parity_density")
    # ALIGNN-FF on the same compositions as DFT
    common = {p["formula"] for p in dft} & {p["formula"] for p in aff}
    s3 = stats([p for p in aff if p["formula"] in common])
    json.dump(
        dict(dft=s1, alignn_ff=s2, alignn_ff_on_dft_set=s3),
        open(os.path.join(DATA, "density_stats.json"), "w"),
        indent=1,
    )
    print(json.dumps(dict(dft=s1, aff=s2, aff_common=s3), indent=1))


if __name__ == "__main__":
    main()
