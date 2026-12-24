"""Score ALIGNN-FF melt-quench runs against the DFT AIMD glasses.

For every alignn_ff_*/<setting>/<jid>_s<seed>/result.json:
  - RDF RMS and mean CN of POSCAR_quench vs DFT runs/<jid>/CONTCAR
    (both fixed cell, same volume)
  - relaxed density vs DFT runs/<jid>/relax/CONTCAR and experiment
Writes aff_vs_dft.csv and prints a per-(model, setting) summary.
"""

import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

ROOT = os.environ.get("AMORPH_ROOT", ".")
DFT = os.path.join(ROOT, "dft-md", "runs")
RC = {
    "JVASP-1002": 2.8,
    "JVASP-1174": 2.9,
    "JVASP-1195": 2.4,
    "JVASP-39": 2.3,
    "JVASP-41": 2.0,
    "JVASP-8118": 2.3,
}
EXP = {
    "JVASP-1002": 2.287,
    "JVASP-41": 2.20,
    "JVASP-8118": 2.85,
    "JVASP-39": None,
    "JVASP-1174": None,
    "JVASP-1195": None,
}


def rho(a):
    return 1.66053906660 * a.get_masses().sum() / a.get_volume()


def rdf(a, rmax=6.0, nb=60):
    d = neighbor_list("d", a, rmax)
    h, e = np.histogram(d, bins=nb, range=(0, rmax))
    r = 0.5 * (e[1:] + e[:-1])
    g = h / (
        len(a) * len(a) / a.get_volume() * 4 * np.pi * r**2 * (e[1] - e[0])
    )
    return g


def cn(a, rc):
    return np.bincount(neighbor_list("i", a, rc), minlength=len(a)).mean()


ref = {}
for jid in RC:
    md = os.path.join(DFT, jid, "CONTCAR")
    rl = os.path.join(DFT, jid, "relax", "CONTCAR")
    if os.path.exists(md):
        a = read(md)
        ref[jid] = dict(
            g=rdf(a),
            cn=cn(a, RC[jid]),
            rho_relax=(
                rho(read(rl))
                if os.path.exists(
                    os.path.join(DFT, jid, "relax", "wall_time.txt")
                )
                else None
            ),
        )

rows = []
for f in sorted(
    glob.glob(os.path.join(ROOT, "alignn_ff_*", "*", "*", "result.json"))
):
    d = os.path.dirname(f)
    model, setting = d.split("/")[-3], d.split("/")[-2]
    r = json.load(open(f))
    jid = r["jid"]
    if jid not in ref:
        continue
    q = read(os.path.join(d, "POSCAR_quench"))
    g = rdf(q)
    row = dict(
        model=model,
        setting=setting,
        jid=jid,
        seed=r["seed"],
        rdf_rms=float(np.sqrt(np.mean((g - ref[jid]["g"]) ** 2))),
        cn=cn(q, RC[jid]),
        cn_dft=ref[jid]["cn"],
        rho_relaxed=r["rho_relaxed"],
        rho_dft_relaxed=ref[jid]["rho_relax"],
        rho_exp=EXP[jid],
        relax_converged=r["relax_converged"],
        wall_s=r["wall_s"],
    )
    if row["rho_dft_relaxed"]:
        row["drho_dft_pct"] = 100 * (
            row["rho_relaxed"] / row["rho_dft_relaxed"] - 1
        )
    if row["rho_exp"]:
        row["drho_exp_pct"] = 100 * (row["rho_relaxed"] / row["rho_exp"] - 1)
    rows.append(row)

keys = sorted(
    {k for r in rows for k in r},
    key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99,
)
with open(os.path.join(ROOT, "aff_vs_dft.csv"), "w") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

agg = defaultdict(list)
for r in rows:
    agg[(r["model"], r["setting"])].append(r)
print(
    f"{'model':26s}{'setting':10s}{'n':>4s}{'RDF_rms':>9s}{'|dCN|':>7s}"
    f"{'|drho_dft|%':>12s}{'|drho_exp|%':>12s}"
)
for (m, s), rs in sorted(agg.items()):

    def mean(k):
        v = [abs(x[k]) for x in rs if x.get(k) is not None]
        return f"{np.mean(v):.2f}" if v else "-"

    dcn = np.mean([abs(x["cn"] - x["cn_dft"]) for x in rs])
    print(
        f"{m:26s}{s:10s}{len(rs):4d}{mean('rdf_rms'):>9s}{dcn:7.2f}"
        f"{mean('drho_dft_pct'):>12s}{mean('drho_exp_pct'):>12s}"
    )
