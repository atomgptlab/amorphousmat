"""Fig. 2: glass density from DFT and ALIGNN-FF vs SciGlass experiment.

usage (from the project root): python scripts/plot_parity.py
Reads data/sciglass_dft.csv, data/aff_sciglass.csv, data/uff_sciglass_bench.csv
and data/uff_gpu_hours_bench.csv (universal MLFF densities and GPU-hours on the
same glasses, from multiple_uff_bench/collect.py and gpu_hours.py on the
cluster); writes figures/parity_density.{pdf,png} and data/density_stats.json
(incl. MAE of every MLFF, none excluded).
"""

import csv
import json
import os
import re
import statistics as st

import numpy as np
from figstyle import AFF, DATA, DFT, GRID, INK, LIGHT, MUTED, SEQ
from figstyle import clean, label, plt, save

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
YLO, YHI = -0.9, 1.55  # signed error, g/cm3; beyond: drawn at edge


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
        mae_gcc=st.mean(abs(p["calc"] - p["exp"]) for p in pts),
        mean_signed_gcc=st.mean(p["calc"] - p["exp"] for p in pts),
        mae_pct=st.mean(ae),
        median_ae_pct=st.median(ae),
        mean_signed_pct=st.mean(err),
        within5=sum(v <= 5 for v in ae),
        within02_gcc=sum(abs(p["calc"] - p["exp"]) <= 0.2 for p in pts),
        within10=sum(v <= 10 for v in ae),
        pearson_r=float(np.corrcoef(x, y)[0, 1]),
    )


def parity(ax, pts, color, title, lo, hi):
    ax.fill_between(
        [lo, hi],
        [lo - 0.2, hi - 0.2],
        [lo + 0.2, hi + 0.2],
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
        f"N = {S['n']}\nMAE = {S['mae_gcc']:.3f} g cm$^{{-3}}$\n"
        f"Mean signed = {S['mean_signed_gcc']:+.3f} g cm$^{{-3}}$\n"
        f"Within ±0.2 g cm$^{{-3}}$: {S['within02_gcc']}/{S['n']}\n"
        f"r = {S['pearson_r']:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        color=INK,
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
    ax.axhspan(-0.2, 0.2, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    for k, f in enumerate(fams):
        for off, pts, c in ((-0.18, dft, DFT), (0.18, aff, AFF)):
            e = [
                p["calc"] - p["exp"] for p in pts if family(p["formula"]) == f
            ]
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
                    f"{vi:+.2f}",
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
    ax.set_ylim(YLO, YHI)
    ax.set_xticks(range(len(fams)))
    two = {
        "Other oxide": "Other\noxide",
        "Chalcogenide": "Chalco-\ngenide",
        "Phosphate": "Phos-\nphate",
        "Germanate": "Germa-\nnate",
    }
    ax.set_xticklabels([two.get(f, f) for f in fams], fontsize=7)
    ax.set_xlim(-0.6, len(fams) - 0.4)
    ax.set_ylabel(r"Density error vs experiment (g cm$^{-3}$)")
    ax.scatter([], [], s=12, color=DFT, label="DFT")
    ax.scatter([], [], s=12, color=AFF, label="ALIGNN-FF")
    ax.plot([], [], color=INK, lw=1.6, label="Median")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("Signed error by glass family", loc="left", color=INK)
    clean(ax)
    ax.grid(axis="x", visible=False)


UFF_NAME = {
    "m3gnet-matpes-pbe": "M3GNet-MatPES",
    "tensornet-matpes-pbe": "TensorNet-MatPES",
    "chgnet-0.3": "CHGNet 0.3",
    "mace-mp-0": "MACE-MP-0",
    "mace-mpa-0": "MACE-MPA-0",
    "mace-omat-0": "MACE-OMAT-0",
    "sevennet-0": "SevenNet-0",
    "sevennet-l3i5": "SevenNet-l3i5",
    "sevennet-mf-ompa": "SevenNet-MF-ompa",
    "orb-v2": "ORB v2",
    "orb-v3-cons-inf-mpa": "ORB v3 (MPA)",
    "orb-v3-cons-inf-omat": "ORB v3 (OMat)",
    "mattersim-1m": "MatterSim 1M",
    "mattersim-5m": "MatterSim 5M",
    "nequip-oam-l": "NequIP-OAM-L",
    "nequip-oam-xl": "NequIP-OAM-XL",
    "allegro-oam-l": "Allegro-OAM-L",
    "pet-oam-xl": "PET-OAM-XL",
    "grace-2l-oam": "GRACE-2L-OAM",
    "grace-1l-oam": "GRACE-1L-OAM",
    "uma-s-1p2p1": "UMA-S 1.2.1",
    "uma-m-1p1": "UMA-M 1.1",
}
UFF_EXCLUDE = set()


def mlff_mae():
    """Density MAE (g/cm3) and MAE (%) vs SciGlass on the DFT glass set for
    every model that has all of those glasses, plus ALIGNN-FF, DFT and the
    parent crystal."""
    ref = {
        r["jid"]: r
        for r in csv.DictReader(open(os.path.join(DATA, "sciglass_dft.csv")))
    }
    rho = {}
    for r in csv.DictReader(
        open(os.path.join(DATA, "uff_sciglass_bench.csv"))
    ):
        if r["jid"] in ref and r["model"] in UFF_NAME:
            rho.setdefault(r["model"], {})[r["jid"]] = float(r["rho_model"])
    for r in csv.DictReader(open(os.path.join(DATA, "aff_sciglass.csv"))):
        if r["jid"] in ref:
            rho.setdefault("alignn-ff", {})[r["jid"]] = float(r["rho_relaxed"])
    rho["dft"] = {j: float(r["rho_dft"]) for j, r in ref.items()}
    rho["crystal"] = {j: float(r["rho_cryst"]) for j, r in ref.items()}
    gcc, pct = {}, {}
    for m, d in rho.items():
        if len(d) < len(ref):
            continue  # still running
        e = {j: float(ref[j]["rho_exp"]) for j in ref}
        gcc[m] = float(np.mean([abs(d[j] - e[j]) for j in ref]))
        pct[m] = float(np.mean([abs(d[j] / e[j] - 1) * 100 for j in ref]))
    return gcc, pct, len(ref)


def gpu_hours():
    """GPU-hours on the same glasses (multiple_uff_bench/gpu_hours.py:
    per-glass wall time / glasses sharing the GPU). CPU-only runs skipped."""
    out = {}
    for r in csv.DictReader(
        open(os.path.join(DATA, "uff_gpu_hours_bench.csv"))
    ):
        if r["device"] == "gpu":
            m = r["model"]
            out["alignn-ff" if m == "alignn-ff-matpes-pbe" else m] = float(
                r["gpu_hours"]
            )
    return out


def mlff_bars(ax, mae, gh, n):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    names = dict(
        UFF_NAME,
        **{
            "alignn-ff": "ALIGNN-FF",
            "dft": "DFT",
            "crystal": "Parent crystal",
        },
    )
    ms = sorted((m for m in mae if m not in UFF_EXCLUDE), key=lambda m: mae[m])
    y = np.arange(len(ms))[::-1]
    v = [mae[m] for m in ms]
    cmap = LinearSegmentedColormap.from_list("gpuh", SEQ[1:])
    hs = [gh[m] for m in ms if m in gh]
    norm = LogNorm(vmin=min(hs) * 0.9, vmax=max(hs) * 1.1)
    c = [cmap(norm(gh[m])) if m in gh else LIGHT for m in ms]
    bars = ax.barh(y, v, height=0.72, color=c, edgecolor="white", lw=0.8)
    for b, m in zip(bars, ms):
        if m not in gh:  # DFT / crystal: no MLFF cost shown
            b.set_hatch("////")
            b.set_edgecolor("white")
    for yi, m, x in zip(y, ms, v):
        ax.text(
            x + 0.005,
            yi,
            f"{x:.3f}",
            va="center",
            fontsize=6.3,
            color=INK if m == "alignn-ff" else MUTED,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([names[m] for m in ms], fontsize=6.5)
    for t, m in zip(ax.get_yticklabels(), ms):
        if m == "alignn-ff":
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_xlim(0, max(v) * 1.5)
    ax.set_ylim(-0.6, len(ms) - 0.4)
    ax.set_xlabel(r"Density MAE vs SciGlass (g cm$^{-3}$)")
    ax.set_title(f"MLFFs, same {n} glasses", loc="left", color=INK)
    clean(ax)
    ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = ax.inset_axes([0.64, 0.62, 0.33, 0.03])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    ticks = [t for t in (1, 2, 5, 10, 20, 50) if norm.vmin <= t <= norm.vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([str(t) for t in ticks])
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=6.3, length=2)
    cb.outline.set_visible(False)
    cax.set_title("GPU hours", fontsize=6.8, color=INK, pad=3)


def main():
    dft = load("sciglass_dft.csv", "rho_dft")
    aff_all = load("aff_sciglass.csv", "rho_relaxed")
    # panels b and c: ALIGNN-FF on the same glasses as DFT
    dft_f = {p["formula"] for p in dft}
    aff = [p for p in aff_all if p["formula"] in dft_f]
    allv = [v for p in dft + aff for v in (p["exp"], p["calc"])]
    lo, hi = 0.9 * min(allv), 1.05 * max(allv)
    fig = plt.figure(figsize=(7.2, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0])
    top = gs[0].subgridspec(1, 2)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1])
    a, b, c, d = (
        fig.add_subplot(top[0, 0]),
        fig.add_subplot(top[0, 1]),
        fig.add_subplot(bot[0, 0]),
        fig.add_subplot(bot[0, 1]),
    )
    s1 = parity(a, dft, DFT, "DFT (OptB88vdW)", lo, hi)
    s2 = parity(b, aff, AFF, "ALIGNN-FF", lo, hi)
    a.set_ylabel(r"Computed density (g cm$^{-3}$)")
    by_family(c, dft, aff)
    mae, mae_pct, n100 = mlff_mae()
    gh = gpu_hours()
    mlff_bars(d, mae, gh, n100)
    for ax, t in zip((a, b, c, d), "abcd"):
        label(ax, t)
    save(fig, "parity_density")
    # ALIGNN-FF on the same compositions as DFT
    s3 = stats(aff_all)
    json.dump(
        dict(
            dft=s1,
            alignn_ff=s2,
            alignn_ff_all=s3,
            mlff_mae_gcc_all={k: round(x, 3) for k, x in mae.items()},
            mlff_mae_pct_all={k: round(x, 2) for k, x in mae_pct.items()},
            mlff_gpu_hours={k: round(x, 2) for k, x in gh.items()},
            mlff_excluded_from_panel_d=sorted(UFF_EXCLUDE),
        ),
        open(os.path.join(DATA, "density_stats.json"), "w"),
        indent=1,
    )
    print(json.dumps(dict(dft=s1, aff=s2, aff_all=s3), indent=1))


if __name__ == "__main__":
    main()
