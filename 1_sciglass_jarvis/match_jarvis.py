"""Match SciGlass glasses with measured density to JARVIS dft_3d.

Composition key: elements sorted, integer ratios reduced (same as
sciglass_density.py). For every SciGlass composition whose key equals the
reduced formula of a dft_3d crystal, keep the lowest formation-energy entry.
Writes sciglass_jarvis_matches.csv.
"""

import csv
import io
import json
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from functools import reduce
from math import gcd

csv.field_size_limit(10**9)
D = sys.argv[1]  # SciGlass data dir
DFT3D = sys.argv[2]  # dft_3d json
NEL = [
    int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,2").split(",")
]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 6  # ratio resolution
OUT = sys.argv[5] if len(sys.argv) > 5 else "sciglass_jarvis_matches.csv"
SYM = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn "
    "Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U"
).split()


def rows(name):
    z = zipfile.ZipFile(f"{D}/{name}.csv.zip")
    f = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")
    return csv.DictReader(f, delimiter="\t")


def key_from_counts(c):
    g = reduce(gcd, c.values())
    return "".join(
        f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in sorted(c)
    )


dens = {}
for r in rows("SciGK"):
    try:
        x = float(r.get("DENSITY", ""))
    except ValueError:
        continue
    if 0.5 < x < 15:
        dens[(r["KOD"], r["GLASNO"])] = x

glass = defaultdict(list)
for r in rows("AtMol"):
    k = (r["Kod"], r["GlasNo"])
    if k not in dens:
        continue
    el = {}
    for z, v in r.items():
        if z in ("Kod", "GlasNo") or not v:
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        if x > 0.05:
            el[SYM[int(z)]] = x
    if len(el) not in NEL:
        continue
    m = min(el.values())
    ints = {e: round(v / m * RES) for e, v in el.items()}
    glass[key_from_counts(ints)].append(dens[k])

best = {}
for e in json.load(open(DFT3D)):
    c = Counter(e["atoms"]["elements"])
    if len(c) not in NEL:
        continue
    k = key_from_counts(c)
    if k not in glass:
        continue
    if (
        e["spg_symbol"] == "Pm-3m"
        and len(c) > 2
        and len(e["atoms"]["elements"]) <= 5
    ):
        continue  # hypothetical ABO3 cubic perovskite prototypes
    ef = e.get("formation_energy_peratom")
    ef = ef if isinstance(ef, (int, float)) else 9.0
    if k not in best or ef < best[k][0]:
        best[k] = (ef, e)

out = []
for k, v in glass.items():
    if k not in best:
        continue
    ef, e = best[k]
    v = sorted(v)
    q1, q3 = statistics.quantiles(v, n=4)[0::2] if len(v) > 1 else (v[0], v[0])
    out.append(
        dict(
            formula=k,
            n_meas=len(v),
            rho_median=round(statistics.median(v), 3),
            rho_q1=round(q1, 3),
            rho_q3=round(q3, 3),
            jid=e["jid"],
            spg=e["spg_symbol"],
            natoms_prim=len(e["atoms"]["elements"]),
            encut=e.get("encut"),
            form_enp=round(ef, 3),
        )
    )
out.sort(key=lambda r: -r["n_meas"])
with open(OUT, "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("SciGlass compositions with", NEL, "elements:", len(glass))
print(
    "matched to dft_3d:",
    len(out),
    " with >=3 measurements:",
    sum(r["n_meas"] >= 3 for r in out),
)
for r in out:
    print(r)
