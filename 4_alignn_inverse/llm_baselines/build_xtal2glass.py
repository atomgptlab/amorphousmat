"""Build crystal -> glass text data for AmorphGPT-X.

Takes the AmorphGPT (formula, density) split (data/aff80/{train,val,test})
and swaps the prompt for the JARVIS crystal unit cell plus the size of the
glass supercell, so the model maps a crystal structure to the ALIGNN-FF
melt-quench glass. The density is not given; the model has to infer it.
The target text and the split are unchanged, so results compare directly
with AmorphGPT and ALIGNN-CSP.

    python build_xtal2glass.py --src data/aff80 --out data/xtal2glass80 \
        --runs ../alignn_ff_jarvis/matpes_pbe \
        --jarvis ../alignn_ff_jarvis/jarvis_all.jsonl
"""

import argparse
import json
import os

import numpy as np


def params(lat):
    a, b, c = np.linalg.norm(lat, axis=1)

    def ang(u, v):
        x = np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
        return np.degrees(np.arccos(np.clip(x, -1, 1)))

    return (
        a,
        b,
        c,
        ang(lat[1], lat[2]),
        ang(lat[0], lat[2]),
        ang(lat[0], lat[1]),
    )


def crystal_text(atoms):
    lat = np.array(atoms["lattice_mat"])
    xyz = np.array(atoms["coords"])
    if atoms.get("cartesian", True):
        xyz = xyz @ np.linalg.inv(lat)
    xyz = xyz % 1.0
    p = params(lat)
    out = [
        f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f}",
        f"{p[3]:.0f} {p[4]:.0f} {p[5]:.0f}",
    ]
    order = sorted(range(len(xyz)), key=lambda i: atoms["elements"][i])
    els = atoms["elements"]
    out += [
        f"{els[i]} {xyz[i][0]:.3f} {xyz[i][1]:.3f} {xyz[i][2]:.3f}"
        for i in order
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--jarvis", required=True)
    a = ap.parse_args()
    need = set()
    src = {}
    for s in ("train", "val", "test"):
        src[s] = json.load(open(os.path.join(a.src, f"{s}.json")))
        need |= {r["id"] for r in src[s]}
    cryst = {}
    for ln in open(a.jarvis):
        d = json.loads(ln)
        if d["id"] in need:
            cryst[d["id"]] = d["atoms"]
    os.makedirs(a.out, exist_ok=True)
    for s, recs in src.items():
        out, miss = [], 0
        for r in recs:
            if r["id"] not in cryst:
                miss += 1
                continue
            res = json.load(
                open(os.path.join(a.runs, f"{r['id']}_s0", "result.json"))
            )
            sc = "x".join(str(x) for x in res["supercell"])
            inp = (
                "The crystal structure (lattice lengths, angles, atom types "
                "and fractional coordinates) is:\n"
                f"{crystal_text(cryst[r['id']])}\n"
                f"Make a {sc} supercell ({r['natoms']} atoms), melt and "
                "quench it. Generate the amorphous structure description "
                "with lattice lengths, angles, coordinates and atom types."
            )
            out.append(
                dict(
                    r,
                    instruction="Below is a crystalline material; describe "
                    "its amorphous (glass) structure.",
                    input=inp,
                    supercell=sc,
                )
            )
        json.dump(out, open(os.path.join(a.out, f"{s}.json"), "w"))
        L = [len(x["input"]) + len(x["output"]) for x in out]
        print(
            s,
            len(out),
            "missing",
            miss,
            "chars mean/max",
            int(np.mean(L)),
            max(L),
        )


if __name__ == "__main__":
    main()
