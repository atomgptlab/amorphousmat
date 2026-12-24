"""Fig. 5: ALIGNN-Inverse diffusion model on the held-out test glasses.

usage (from the project root): python scripts/fig5_generative.py
Reads data/csp_test_metrics.csv (scripts/csp_metrics.py) and
data/ccrmsd_test.csv (scripts/ccrmsd_metrics.py); writes
figures/fig5_generative.{pdf,png} and data/csp_stats.json.
"""

import csv
import json
import os

import numpy as np
from figstyle import (
    CSP,
    DATA,
    GREY,
    GRID,
    INK,
    LIGHT,
    MUTED,
    VIOLET,
    clean,
    label,
    plt,
    save,
)

CC_EXCLUDE = {"JVASP-7565"}


def col(rows, k):
    out = []
    for r in rows:
        try:
            out.append(float(r[k]))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.array(out)


def main():
    rows = list(
        csv.DictReader(open(os.path.join(DATA, "csp_test_metrics.csv")))
    )
    n = len(rows)
    ok = np.array([r["ok"] == "True" for r in rows])
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), constrained_layout=True)
    st = dict(n=n, valid=float(ok.mean()))
    # (a) density
    ax = axs[0, 0]
    t, g = col(rows, "rho_target"), col(rows, "rho_gen")
    m = np.isfinite(g)
    err = (g[m] / t[m] - 1) * 100
    hi = np.nanmax(np.r_[t, g[m]]) * 1.05
    ax.fill_between(
        [0, hi], [0, hi * 0.9], [0, hi * 1.1], color=GRID, alpha=0.6, lw=0
    )
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1)
    ax.scatter(t[m], g[m], s=8, color=CSP, alpha=0.7, edgecolor="none")
    st.update(
        rho_mae_pct=float(np.mean(np.abs(err))),
        rho_median_ae_pct=float(np.median(np.abs(err))),
        rho_within5=float(np.mean(np.abs(err) < 5)),
        rho_r=float(np.corrcoef(t[m], g[m])[0, 1]),
    )
    ax.text(
        0.04,
        0.96,
        f"N = {m.sum()}\nMedian |err| = "
        f"{st['rho_median_ae_pct']:.1f}%\nWithin ±5%: "
        f"{100 * st['rho_within5']:.0f}%\nr = {st['rho_r']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(r"Target density (ALIGNN-FF glass, g cm$^{-3}$)")
    ax.set_ylabel(r"Generated density (g cm$^{-3}$)")
    ax.set_title("Density conditioning", loc="left")
    clean(ax)
    label(ax, "a")
    # (b) ccRMSD (atombench): max |AMD_100(gen) - AMD_100(ref)| per glass
    ax = axs[0, 1]
    cc = list(csv.DictReader(open(os.path.join(DATA, "ccrmsd_test.csv"))))
    # HS (JVASP-7565): reference glass at 0.006 g/cm3, AMD distances ~36 A
    cc = [r for r in cc if r["id"] not in CC_EXCLUDE]
    series = [
        ("ALIGNN-Inverse", col(cc, "ccrmsd_csp"), CSP),
        ("AtomGPT-Inverse", col(cc, "ccrmsd_agpt"), VIOLET),
        ("AtomGPT-Inverse-X (Qwen)", col(cc, "ccrmsd_agptx_qwen"), VIOLET),
        (
            "AtomGPT-Inverse-X (Mistral)",
            col(cc, "ccrmsd_agptx_mistral"),
            VIOLET,
        ),
        ("Random other glass", col(cc, "ccrmsd_randglass"), GREY),
        ("Random positions", col(cc, "ccrmsd_gas"), LIGHT),
    ]
    st["ccrmsd"] = {}
    names, vals, cols = [], [], []
    for name, v, c in series:
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        names.append(f"{name}\n(n = {len(v)})")
        vals.append(v)
        cols.append(c)
        st["ccrmsd"][name] = dict(
            n=int(len(v)),
            ccrmsd=float(np.sqrt(np.mean(v**2))),
            median=float(np.median(v)),
        )
    ypos = np.arange(len(vals))[::-1]
    # matplotlib >= 3.10 uses orientation=, older versions vert=
    import matplotlib

    mpl_v = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    horiz = (
        dict(orientation="horizontal")
        if mpl_v >= (3, 10)
        else dict(vert=False)
    )
    bp = ax.boxplot(
        vals,
        positions=ypos,
        **horiz,
        widths=0.55,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color=INK, lw=1.6),
        whiskerprops=dict(color=MUTED, lw=1),
        capprops=dict(color=MUTED, lw=1),
    )
    for patch, c in zip(bp["boxes"], cols):
        patch.set(facecolor=c, edgecolor="white", alpha=0.85, lw=1)
    for y, name in zip(ypos, st["ccrmsd"]):
        ax.text(
            4.5,
            y,
            f"{st['ccrmsd'][name]['ccrmsd']:.2f}",
            va="center",
            fontsize=7,
            color=INK,
        )
    ax.text(4.5, ypos[0] + 0.55, "ccRMSD", fontsize=6.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 9)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=6.5)
    ax.set_xlabel("AMD distance to reference glass (Å)")
    ax.set_title("Structural agreement", loc="left")
    clean(ax)
    label(ax, "b")
    # (c) coordination
    ax = axs[1, 0]
    x, y = col(rows, "cn_ref"), col(rows, "cn_gen")
    m = np.isfinite(x) & np.isfinite(y)
    hi = np.percentile(np.r_[x[m], y[m]], 99.5) * 1.1
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1)
    ax.scatter(x[m], y[m], s=8, color=CSP, alpha=0.7, edgecolor="none")
    st["cn_mae"] = float(np.mean(np.abs(x[m] - y[m])))
    st["cn_r"] = float(np.corrcoef(x[m], y[m])[0, 1])
    ax.text(
        0.04,
        0.96,
        f"MAE = {st['cn_mae']:.2f}\nr = {st['cn_r']:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Mean coordination, reference glass")
    ax.set_ylabel("Mean coordination, generated")
    ax.set_title("Local coordination", loc="left")
    clean(ax)
    label(ax, "c")
    # (d) ALIGNN-FF energy relative to the reference glass
    ax = axs[1, 1]
    e0, e1, er = (
        col(rows, "e_gen"),
        col(rows, "e_gen_relax"),
        col(rows, "e_ref"),
    )
    d0, d1 = (e0 - er) * 1000, (e1 - er) * 1000
    m0, m1 = np.isfinite(d0), np.isfinite(d1)
    if m1.sum():
        lo, hi = -150, 300
        bins = np.linspace(lo, hi, 46)
        ax.hist(
            np.clip(d0[m0], lo, hi),
            bins,
            histtype="step",
            lw=1.4,
            color=MUTED,
            label=f"As generated (median " f"{np.median(d0[m0]):.0f})",
        )
        ax.hist(
            np.clip(d1[m1], lo, hi),
            bins,
            color=CSP,
            alpha=0.85,
            label=f"After ALIGNN-FF relax (median "
            f"{np.median(d1[m1]):.0f})",
        )
        ax.axvline(0, color=INK, lw=1)
        st.update(
            n_relaxed=int(m1.sum()),
            de_gen_median_meV=float(np.median(d0[m0])),
            de_relax_median_meV=float(np.median(d1[m1])),
            de_relax_within50=float(np.mean(np.abs(d1[m1]) < 50)),
        )
        ax.legend(loc="upper right", fontsize=6.5)
    else:
        ax.text(
            0.5,
            0.5,
            "relaxations pending",
            ha="center",
            transform=ax.transAxes,
            color=MUTED,
        )
    ax.set_xlabel(r"$E - E_{\rm ref\ glass}$ (meV atom$^{-1}$)")
    ax.set_ylabel("Test glasses")
    ax.set_title("Energy vs melt-quench glass", loc="left")
    clean(ax)
    label(ax, "d")
    save(fig, "fig5_generative")
    json.dump(st, open(os.path.join(DATA, "csp_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
