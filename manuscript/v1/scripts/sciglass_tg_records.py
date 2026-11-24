"""Export the SciGlass Tg records behind dft_tables.py's Tg column (standard library only).

Reads SciGK.csv.zip (TG in deg C) and AtMol.csv.zip (composition by atomic number)
from the SciGlass data folder and writes one row per glass that has a Tg and 1-4
elements, with the same filters and composition key as dft_tables.sciglass_tg():
  KOD, GLASNO, key (reduced formula, ratios rounded at 1/6 of the minority element),
  tg_K, composition (element:AtMol value)
The median of tg_K over rows with the same key, and their count, are dft_tables.py's
tg_K and tg_n. With a sciglass_dft.csv as third argument, it checks that, prints any
mismatch, and exits 3 if there is one.

    python3 sciglass_tg_records.py <sciglass data dir> <out.csv> [sciglass_dft.csv]
"""

import csv
import io
import statistics
import sys
import zipfile
from collections import defaultdict
from functools import reduce
from math import gcd

SYM = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn "
    "Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U"
).split()


def key_from_counts(c):  # as in dft_tables.py
    g = reduce(gcd, c.values())
    return "".join(f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in sorted(c))


def rows(d, name):  # as in dft_tables.py
    z = zipfile.ZipFile(f"{d}/{name}.csv.zip")
    f = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")
    return csv.DictReader(f, delimiter="\t")


def main():
    csv.field_size_limit(10**9)
    d, out = sys.argv[1], sys.argv[2]
    tg = {}
    for r in rows(d, "SciGK"):
        try:
            x = float(r.get("TG", ""))
        except ValueError:
            continue
        if -150 < x < 2000:  # deg C
            tg[(r["KOD"], r["GLASNO"])] = x + 273.15
    recs = []
    for r in rows(d, "AtMol"):
        k = (r["Kod"], r["GlasNo"])
        if k not in tg:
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
        if not 1 <= len(el) <= 4:
            continue
        m = min(el.values())
        key = key_from_counts({e: round(v / m * 6) for e, v in el.items()})
        comp = " ".join(f"{e}:{el[e]:g}" for e in sorted(el))
        recs.append(dict(KOD=k[0], GLASNO=k[1], key=key, tg_K=tg[k], composition=comp))  # full precision, so medians match
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["KOD", "GLASNO", "key", "tg_K", "composition"])
        w.writeheader()
        w.writerows(recs)
    by = defaultdict(list)
    for r in recs:
        by[r["key"]].append(r["tg_K"])
    print(f"{len(tg)} SciGlass glasses with Tg; {len(recs)} with 1-4 elements; {len(by)} compositions -> {out}")
    if len(sys.argv) > 3:
        bad = 0
        n = 0
        for r in csv.DictReader(open(sys.argv[3])):
            n += 1
            v = by.get(r["formula"], [])
            want = (round(statistics.median(v)) if v else None, len(v))
            got = (int(r["tg_K"]) if r["tg_K"] else None, int(r["tg_n"]))
            if want != got:
                bad += 1
                print(f"mismatch {r['formula']}: sciglass_dft.csv {got}, records {want}")
        print(f"checked {n} glasses against {sys.argv[3]}: {bad} mismatches")
        if bad:
            sys.exit(3)


if __name__ == "__main__":
    main()
