"""Build AmorphGPT text data: (formula, amorphous density) -> glass structure.

Reads ALIGNN-FF melt-quench runs (<id>_s0/{result.json,POSCAR_relaxed}),
keeps finished, converged runs with natoms <= --max-atoms and a sane density,
and writes DiffractGPT-style records (instruction/input/output/id) to
<out>/{train,val,test}.json, split by reduced formula (no formula shared
between splits).

Output text: "a b c\nalpha beta gamma\nEl x y z" (fractional, 3 decimals),
the same layout as get_crystal_string_t.
"""

import argparse
import glob
import json
import os
import random
from collections import Counter
from math import gcd
from functools import reduce

import numpy as np

AMU_A3 = 1.66053906660
MASS = {}


def read_poscar(path):
    L = open(path).read().split("\n")
    s = float(L[1].split()[0])
    lat = np.array([[float(x) for x in L[i].split()[:3]] for i in (2, 3, 4)])
    lat *= s
    els = L[5].split()
    cnt = [int(x) for x in L[6].split()]
    mode = L[7].strip()[0].lower()
    n = sum(cnt)
    xyz = np.array(
        [[float(x) for x in L[8 + i].split()[:3]] for i in range(n)]
    )
    if mode in "ck":
        xyz = xyz @ np.linalg.inv(lat)
    species = [e for e, c in zip(els, cnt) for _ in range(c)]
    return lat, species, xyz % 1.0


def params(lat):
    a, b, c = np.linalg.norm(lat, axis=1)

    def ang(u, v):
        return np.degrees(
            np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))
        )

    return (
        a,
        b,
        c,
        ang(lat[1], lat[2]),
        ang(lat[0], lat[2]),
        ang(lat[0], lat[1]),
    )


def formula(species):
    c = Counter(species)
    return "".join(f"{e}{c[e]}" for e in sorted(c))


def reduced(species):
    c = Counter(species)
    g = reduce(gcd, c.values())
    return "".join(
        f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in sorted(c)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-atoms", type=int, default=80)
    p.add_argument("--frac-val", type=float, default=0.05)
    p.add_argument("--frac-test", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    recs, why = [], Counter()
    for f in sorted(glob.glob(os.path.join(a.runs, "*_s0/result.json"))):
        r = json.load(open(f))
        d = os.path.dirname(f)
        if r.get("status") != "done":
            why["not_done"] += 1
            continue
        if not r.get("relax_converged"):
            why["not_converged"] += 1
            continue
        if r["natoms"] > a.max_atoms:
            why["too_many_atoms"] += 1
            continue
        ratio = r["rho_relaxed"] / r["rho_crystal"]
        if not 0.5 < ratio < 1.3:
            why["density_outlier"] += 1
            continue
        lat, sp, xyz = read_poscar(os.path.join(d, "POSCAR_relaxed"))
        pa = params(lat)
        out = [
            f"{pa[0]:.2f} {pa[1]:.2f} {pa[2]:.2f}",
            f"{pa[3]:.0f} {pa[4]:.0f} {pa[5]:.0f}",
        ]
        out += [
            f"{e} {x:.3f} {y:.3f} {z:.3f}" for e, (x, y, z) in zip(sp, xyz)
        ]
        inp = (
            f"The chemical formula is: {formula(sp)}.\n"
            f"The amorphous density is: {r['rho_relaxed']:.2f} g/cm3.\n"
            "Generate atomic structure description with lattice lengths, "
            "angles, coordinates and atom types."
        )
        recs.append(
            dict(
                instruction="Below is a description of an amorphous "
                "material.",
                input=inp,
                output="\n".join(out),
                id=r["id"],
                reduced=reduced(sp),
                rho=r["rho_relaxed"],
                natoms=r["natoms"],
            )
        )
    why["kept"] = len(recs)
    forms = sorted({r["reduced"] for r in recs})
    random.Random(a.seed).shuffle(forms)
    nv, nt = int(a.frac_val * len(forms)), int(a.frac_test * len(forms))
    split = {f: "test" for f in forms[:nt]}
    split.update({f: "val" for f in forms[nt : nt + nv]})
    os.makedirs(a.out, exist_ok=True)
    for s in ("train", "val", "test"):
        sub = [r for r in recs if split.get(r["reduced"], "train") == s]
        random.Random(a.seed).shuffle(sub)
        json.dump(sub, open(os.path.join(a.out, f"{s}.json"), "w"))
        why[s] = len(sub)
    print(dict(why))


if __name__ == "__main__":
    main()
