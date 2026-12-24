"""Count SciGlass entries with measured density, by composition complexity."""

import csv
import io
import statistics
import sys
import zipfile
from collections import defaultdict
from math import gcd

csv.field_size_limit(10**9)
D = sys.argv[1]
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


dens = {}
for r in rows("SciGK"):
    v = r.get("DENSITY", "")
    try:
        x = float(v)
    except ValueError:
        continue
    if 0.5 < x < 15:
        dens[(r["KOD"], r["GLASNO"])] = x
print("glasses with density:", len(dens))

comp = defaultdict(list)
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
    if not el:
        continue
    tot = sum(el.values())
    # formula with integer ratios (resolution 1/24 of smallest)
    m = min(el.values())
    ints = {e: round(v / m * 6) for e, v in el.items()}
    g = 0
    for v in ints.values():
        g = gcd(g, v)
    f = "".join(
        f"{e}{ints[e] // g if ints[e] // g > 1 else ''}" for e in sorted(ints)
    )
    comp[len(el)].append((f, dens[k], tot))

for n in sorted(comp):
    if n > 6:
        break
    forms = defaultdict(list)
    for f, d, _ in comp[n]:
        forms[f].append(d)
    print(
        f"{n} elements: {len(comp[n])} glasses, {len(forms)} distinct "
        "compositions"
    )
print(">6 elements:", sum(len(v) for k, v in comp.items() if k > 6))
for n in (1, 2):
    forms = defaultdict(list)
    for f, d, _ in comp[n]:
        forms[f].append(d)
    print(f"--- {n}-element compositions with density (n, median g/cm3):")
    out = sorted(forms.items(), key=lambda kv: -len(kv[1]))
    print(
        "  "
        + "; ".join(
            f"{f} {len(v)} {statistics.median(v):.2f}" for f, v in out[:80]
        )
    )
for want in ("Si", "O2Si", "CSi", "AlN", "AsGa", "OZn"):
    v = [d for f, d, _ in comp[1] + comp[2] if f == want]
    print(want, len(v), sorted(round(x, 3) for x in v)[:12])
