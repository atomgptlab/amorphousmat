"""Collect ALIGNN-FF melt-quench results into CSV tables.

Run in the amorph folder (AMORPH_ROOT) on the machine with the runs:

    python collect_results.py <outdir>

Writes
  aff_sciglass.csv     ALIGNN-FF glasses for the SciGlass compositions
  amorphmat_db.csv.gz  one row per finished database glass (JARVIS,
                       Alexandria hull, OQMD hull)
"""

import csv
import glob
import gzip
import json
import os
import re
import sys
from functools import reduce
from math import gcd

A = os.environ.get("AMORPH_ROOT", ".")
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)


def poscar_formula(path):
    """Reduced formula from a POSCAR species + counts lines."""
    try:
        L = open(path).read().split("\n")
        el, n = L[5].split(), [int(x) for x in L[6].split()]
    except (OSError, ValueError, IndexError):
        return None
    g = reduce(gcd, n)
    return "".join(f"{e}{c // g if c // g > 1 else ''}" for e, c in zip(el, n))


def results(pattern, with_path=False):
    for p in sorted(glob.glob(pattern)):
        try:
            r = json.load(open(p))
        except (OSError, ValueError):
            continue
        if r.get("status") == "done" and r.get("rho_relaxed"):
            yield (p, r) if with_path else r


# ---- SciGlass compositions ---------------------------------------------
keys = (
    "id jid formula n_meas rho_exp rho_q1 rho_q3 natoms rho_crystal "
    "rho_relaxed epot_relaxed relax_steps relax_converged"
).split()
rows = [
    {k: r.get(k) for k in keys}
    for r in results(f"{A}/alignn_ff_sciglass/matpes_pbe/*/result.json")
]
with open(f"{OUT}/aff_sciglass.csv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print("sciglass", len(rows))

# ---- database --------------------------------------------------------------
keys = (
    "source id formula nelem natoms ehull e_above_hull rho_crystal "
    "rho_relaxed "
    "epot_relaxed relax_converged relax_steps t_md_s wall_s device"
).split()
n = 0
with gzip.open(f"{OUT}/amorphmat_db.csv.gz", "wt") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for src in ("jarvis", "alex_hull", "oqmd_hull"):
        m = 0
        for p, r in results(
            f"{A}/alignn_ff_{src}/matpes_pbe/*/result.json", True
        ):
            if not r.get("formula"):  # Alexandria/OQMD: from POSCAR_start
                r["formula"] = poscar_formula(
                    os.path.join(os.path.dirname(p), "POSCAR_start")
                )
            el = set(re.findall(r"[A-Z][a-z]?", r["formula"] or ""))
            d = {k: r.get(k) for k in keys}
            d.update(
                source=src,
                nelem=len(el),
                device="gpu" if r.get("device") == "cuda" else "cpu",
            )
            w.writerow(d)
            m += 1
        print(src, m)
        n += m
print("database", n)
