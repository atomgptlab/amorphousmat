"""ALIGNN-CSP records for amorphous glasses, target = relaxed density.

Uses the same train/val/test ids as the AmorphGPT aff80 split, and the full
precision POSCAR_relaxed from the ALIGNN-FF melt-quench run dirs.

    python build_csp_data.py --split ../amorphgpt/data/aff80 \
        --runs ../alignn_ff_jarvis/matpes_pbe --out data/aff80
"""

import argparse
import json
import os

from jarvis.core.atoms import Atoms
from jarvis.core.specie import Specie

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
Z = {}
for name in ("train", "val", "test"):
    recs, miss = [], 0
    for r in json.load(open(f"{a.split}/{name}.json")):
        d = os.path.join(a.runs, r["id"])
        if not os.path.isdir(d):
            d += "_s0"
        p = os.path.join(d, "POSCAR_relaxed")
        if not os.path.exists(p):
            miss += 1
            continue
        at = Atoms.from_poscar(p)
        res = json.load(open(os.path.join(d, "result.json")))
        els = list(at.elements)
        for e in set(els):
            Z.setdefault(e, Specie(e).Z)
        recs.append(
            dict(
                material_id=r["id"],
                formula=at.composition.reduced_formula,
                target=float(res["rho_relaxed"]),
                lattice_mat=at.lattice_mat.tolist(),
                frac_coords=at.frac_coords.tolist(),
                atomic_numbers=[Z[e] for e in els],
                elements=els,
            )
        )
    json.dump(recs, open(f"{a.out}/{name}.json", "w"))
    print(name, len(recs), "missing", miss, flush=True)
