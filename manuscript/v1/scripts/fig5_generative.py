"""Fig. 5: ALIGNN-CSP diffusion model on the held-out test glasses.

usage (from the project root): python scripts/fig5_generative.py
Reads data/csp_test_metrics.csv (scripts/csp_metrics.py); writes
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
    # (b) RDF similarity vs baselines
    ax = axs[0, 1]
    series = [
        ("ALIGNN-CSP", col(rows, "rdf_cos"), CSP),
        ("AmorphGPT (LLM)", col(rows, "rdf_cos_agpt"), VIOLET),
        ("Random other glass", col(rows, "rdf_cos_randglass"), GREY),
        ("Random positions", col(rows, "rdf_cos_gas"), LIGHT),
    ]
    bins = np.linspace(0, 1, 41)
    st["rdf_cos_median"] = {}
    for name, v, c in series:
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        ax.hist(
            v,
            bins,
            histtype="step",
            lw=1.6,
            color=c,
            label=f"{name} (median {np.median(v):.2f})",
        )
        st["rdf_cos_median"][name] = float(np.median(v))
    ax.set_xlabel("RDF cosine similarity to reference glass")
    ax.set_ylabel("Test glasses")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_title("Pair-distribution agreement", loc="left")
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
    ax.set_title("ALIGNN-FF energy vs melt-quench glass", loc="left")
    clean(ax)
    label(ax, "d")
    save(fig, "fig5_generative")
    json.dump(st, open(os.path.join(DATA, "csp_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
