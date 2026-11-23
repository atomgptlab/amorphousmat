"""Write the LaTeX tables in tables/ from the CSV files in data/.

usage (from the project root): python3 scripts/make_tables.py
Standard library only. data/*.csv are produced by scripts/dft_tables.py
(DFT runs) and by scripts/compare_aff.py (ALIGNN-FF runs).
"""

import csv
import json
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
    "JVASP-1002": "Si", "JVASP-8118": "SiC", "JVASP-39": "AlN",
    "JVASP-41": "SiO2", "JVASP-1174": "GaAs", "JVASP-1195": "ZnO",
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
            tex(r["formula"]), r["jid"].split("-")[1], r["natoms"],
            r["rho_crystal"], r["rho_twostep"],
            r["rho_npt_rt"].replace("pending", "--"),
            r["rho_npt_anneal"].replace("pending", "--"),
            ms(two) if two else "--",
            ms(g[("npt_rt", key)]) if ("npt_rt", key) in g else "--",
            ms(g[("npt_anneal", key)]) if ("npt_anneal", key) in g else "--",
            r["rho_exp"].replace(" (films)", "$^a$").replace(" (lit.)", "$^a$"),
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

# ---- Table: SciGlass DFT vs experiment --------------------------------
sg = read("sciglass_dft.csv")
with open(os.path.join(T, "tab_sciglass.tex"), "w") as fh:
    for r in sg:
        dag = "$^\\dagger$" if int(r["relax_steps"] or 0) >= 300 else ""
        tg = r["tg_K"] or "--"
        fh.write(
            f"{tex(r['formula'])} & {r['jid'].split('-')[1]} & "
            f"{r['natoms']} & {float(r['rho_cryst']):.2f} & "
            f"{float(r['rho_dft']):.3f}{dag} & {float(r['rho_exp']):.3f} "
            f"({float(r['rho_q1']):.2f}--{float(r['rho_q3']):.2f}) & "
            f"{r['n_meas']} & {float(r['err_pct']):+.1f} & {tg} \\\\\n"
        )
s = json.load(open(os.path.join(D, "sciglass_stats.json")))
with open(os.path.join(T, "sciglass_stats.tex"), "w") as fh:
    macro = dict(
        n="sgN", mae_pct="sgMAE", median_ae_pct="sgMedAE",
        mean_signed_pct="sgMeanSigned", within5="sgWithinFive",
        within2="sgWithinTwo", n_over="sgNOver", n_hit_300="sgNCapped",
        n_runs="sgNRuns", n_md_done="sgNMD",
    )
    for k, v in s.items():
        if k in macro:
            fh.write(f"\\newcommand{{\\{macro[k]}}}{{{v}}}\n")
print("tables written to", T)
