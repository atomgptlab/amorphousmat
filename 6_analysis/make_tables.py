"""Write the LaTeX tables in tables/ from the CSV files in data/.

usage (from the project root): python3 scripts/make_tables.py
Standard library only. data/*.csv are produced by scripts/dft_tables.py
(DFT runs) and by scripts/compare_aff.py (ALIGNN-FF runs).
"""

import csv
import json
import random
import os
import re
import statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
T = os.path.join(ROOT, "tables")
os.makedirs(T, exist_ok=True)

MODELS = [
    ("alignn_ff_mptrj", "ALIGNN-FF (MPtrj)"),
    ("alignn_ff_matpes_pbe", "ALIGNN-FF (MatPES-PBE)"),
    ("alignn_ff_matpes_r2scan", "ALIGNN-FF (MatPES-r$^2$SCAN)"),
]
NAMES = {
    "JVASP-1002": "Si",
    "JVASP-8118": "SiC",
    "JVASP-39": "AlN",
    "JVASP-41": "SiO2",
    "JVASP-1174": "GaAs",
    "JVASP-1195": "ZnO",
    "B2O3_JVASP-152827": "B2O3",
}


def tex(f):
    return re.sub(r"(\d+)", r"$_{\1}$", f)


def read(name):
    return list(csv.DictReader(open(os.path.join(D, name))))


def ms(v):
    return "%.3f $\\pm$ %.3f" % (st.mean(v), st.pstdev(v))


aff = read("alignnff_vs_dft.csv")
npt = read("alignnff_npt.csv")
rep = read("dft_reproduction.csv")

# ---- Table: reproduction set, DFT and ALIGNN-FF -----------------------
g = defaultdict(list)
for r in npt:
    g[(r["setting"], r["system"])].append(float(r["rho_relaxed"]))
mq = {}
for r in aff:
    if r["model"] == "alignn_ff_mptrj" and r["setting"] == "dftmatch":
        mq.setdefault(r["jid"], []).append(float(r["rho_relaxed"]))
with open(os.path.join(T, "tab_repro.tex"), "w") as fh:
    for r in rep:
        key = "B2O3_JVASP-152827" if r["formula"] == "B2O3" else r["jid"]
        two = g.get(("dftmatch", key)) or mq.get(r["jid"])
        cells = [
            tex(r["formula"]),
            r["jid"].split("-")[1],
            r["natoms"],
            r["rho_crystal"],
            r["rho_twostep"],
            r["rho_npt_rt"].replace("pending", "--"),
            r["rho_npt_anneal"].replace("pending", "--"),
            ms(two) if two else "--",
            ms(g[("npt_rt", key)]) if ("npt_rt", key) in g else "--",
            ms(g[("npt_anneal", key)]) if ("npt_anneal", key) in g else "--",
            r["rho_exp"].replace(" (films)", "$^a$"),
        ]
        fh.write(" & ".join(cells) + " \\\\\n")

# ---- Table: ALIGNN-FF model comparison vs DFT -------------------------
with open(os.path.join(T, "tab_alignnff_models.tex"), "w") as fh:
    for m, label in MODELS:
        for s, slabel in (("dftmatch", "DFT schedule"), ("dt1", "1 fs")):
            v = [r for r in aff if r["model"] == m and r["setting"] == s]
            if not v:
                continue
            rdf = st.mean(float(r["rdf_rms"]) for r in v)
            dd = st.mean(abs(float(r["drho_dft_pct"])) for r in v)
            cn = st.mean(abs(float(r["cn"]) - float(r["cn_dft"])) for r in v)
            sd = st.mean(
                st.pstdev(
                    [float(r["rho_relaxed"]) for r in v if r["jid"] == j]
                )
                for j in {r["jid"] for r in v}
            )
            fh.write(
                f"{label} & {slabel} & {len(v)} & {rdf:.3f} & {dd:.1f} & "
                f"{cn:.2f} & {sd:.3f} \\\\\n"
            )

# ---- Table: SciGlass DFT and ALIGNN-FF vs experiment -------------------
# Split over two floats (one page holds ~55 rows); MAE row at the end.
sg = read("sciglass_dft.csv")
affd = {r["jid"]: float(r["rho_relaxed"]) for r in read("aff_sciglass.csv")}
lines = []
for r in sg:
    ra = affd.get(r["jid"])
    e = float(r["rho_exp"])
    aff_rho = f"{ra:.3f}" if ra else "--"
    aff_err = f"{(ra / e - 1) * 100:+.1f}" if ra else "--"
    dag = "$^\\dagger$" if int(r["relax_steps"] or 0) >= 300 else ""
    tg = r["tg_K"] or "--"
    lines.append(
        f"{tex(r['formula'])} & {r['jid'].split('-')[1]} & "
        f"{r['natoms']} & {float(r['rho_cryst']):.2f} & {aff_rho} & "
        f"{float(r['rho_dft']):.3f}{dag} & {e:.3f} "
        f"({float(r['rho_q1']):.2f}--{float(r['rho_q3']):.2f}) & "
        f"{r['n_meas']} & {aff_err} & {float(r['err_pct']):+.1f} & "
        f"{tg} \\\\\n"
    )
ex = [float(r["rho_exp"]) for r in sg]


def mae2(p):
    a = st.mean(abs(x - e) for x, e in zip(p, ex))
    b = st.mean(abs(x / e - 1) * 100 for x, e in zip(p, ex))
    return a, b


ca, _ = mae2([float(r["rho_cryst"]) for r in sg])
da, dp = mae2([float(r["rho_dft"]) for r in sg])
aa, ap = mae2([affd[r["jid"]] for r in sg])
lines.append(
    f"\\hline\nMAE (g/cm$^3$; \\%) & & & {ca:.2f} & {aa:.2f} & "
    f"{da:.2f} & & & {ap:.1f} & {dp:.1f} & \\\\\n"
)
HALF = (len(sg) + 1) // 2
with open(os.path.join(T, "tab_sciglass.tex"), "w") as fh:
    fh.writelines(lines[:HALF])
with open(os.path.join(T, "tab_sciglass_b.tex"), "w") as fh:
    fh.writelines(lines[HALF:])

s = json.load(open(os.path.join(D, "sciglass_stats.json")))
with open(os.path.join(T, "sciglass_stats.tex"), "w") as fh:
    macro = dict(
        n="sgN",
        mae_pct="sgMAE",
        median_ae_pct="sgMedAE",
        mean_signed_pct="sgMeanSigned",
        within5="sgWithinFive",
        within2="sgWithinTwo",
        n_over="sgNOver",
        n_hit_300="sgNCapped",
        n_runs="sgNRuns",
        n_md_done="sgNMD",
    )
    for k, v in s.items():
        if k in macro:
            fh.write(f"\\newcommand{{\\{macro[k]}}}{{{v}}}\n")

# ---- density baselines on the DFT benchmark set -------------------------
sg = read("sciglass_dft.csv")
aff = {r["jid"]: r for r in read("aff_sciglass.csv")}
exp_ = [float(r["rho_exp"]) for r in sg]


def mae(pred, ref):
    a = st.mean(abs(p - e) for p, e in zip(pred, ref))
    b = st.mean(abs(p / e - 1) * 100 for p, e in zip(pred, ref))
    return a, b


cry = [float(r["rho_cryst"]) for r in sg]
k = st.median(e / c for e, c in zip(exp_, cry))
rng = random.Random(0)
shuf = [mae(rng.sample(exp_, len(exp_)), exp_) for _ in range(1000)]
m_aff = [r for r in sg if r["jid"] in aff]
base = [
    (
        "Random guess (shuffled exp.)$^a$",
        len(sg),
        st.mean(x[0] for x in shuf),
        st.mean(x[1] for x in shuf),
    ),
    (
        "Set mean density for every glass$^b$",
        len(sg),
        *mae([st.mean(exp_)] * len(sg), exp_),
    ),
    (
        "Set median density for every glass$^b$",
        len(sg),
        *mae([st.median(exp_)] * len(sg), exp_),
    ),
    ("Parent JARVIS-DFT crystal", len(sg), *mae(cry, exp_)),
    (
        f"Parent crystal $\\times$ {k:.3f}$^b$",
        len(sg),
        *mae([k * c for c in cry], exp_),
    ),
    (
        "ALIGNN-FF melt-quench",
        len(m_aff),
        *mae(
            [float(aff[r["jid"]]["rho_relaxed"]) for r in m_aff],
            [float(r["rho_exp"]) for r in m_aff],
        ),
    ),
    (
        "DFT melt-quench (this work)",
        len(sg),
        *mae([float(r["rho_dft"]) for r in sg], exp_),
    ),
]
with open(os.path.join(T, "tab_baselines.tex"), "w") as fh:
    for name, n, a, b in base:
        fh.write(f"{name} & {n} & {a:.2f} & {b:.1f} \\\\\n")
with open(os.path.join(T, "sciglass_stats.tex"), "a") as fh:
    fh.write(f"\\newcommand{{\\sgMAEabs}}{{{base[-1][2]:.2f}}}\n")
    fh.write(f"\\newcommand{{\\sgCrystMAE}}{{{base[3][3]:.1f}}}\n")
    fh.write(f"\\newcommand{{\\sgScaleK}}{{{k:.3f}}}\n")
    fh.write(f"\\newcommand{{\\sgCrystScMAE}}{{{base[4][3]:.1f}}}\n")
    fh.write(f"\\newcommand{{\\sgConstMAE}}{{{base[1][3]:.0f}}}\n")
print("tables written to", T)
