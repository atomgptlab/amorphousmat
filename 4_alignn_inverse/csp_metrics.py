"""Fig. 5 data: per-glass metrics for ALIGNN-Inverse on the held-out test set.

Combines the eval_csp.py samples, the ALIGNN-FF relaxations
(csp_relax.py) and the AtomGPT-Inverse (LLM) evaluation, and adds two
baselines scored with the same RDF cosine: a randomly chosen other test
glass, and random atom positions (ideal gas) in the reference cell.

    python csp_metrics.py --eval csp_eval_test.json --data test.json \
        --relax 'csp_relax_*.jsonl' --agpt eval_e1_full.json \
        --out data/csp_test_metrics.csv
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_csp import rdf  # noqa: E402


def mean_cn(lat, frac, z):
    at = Atoms(numbers=z, cell=lat, scaled_positions=frac, pbc=True)
    i, j, d = neighbor_list("ijd", at, 4.0)
    rc = 1.25 * (covalent_radii[at.numbers[i]] + covalent_radii[at.numbers[j]])
    return float(np.sum(d < rc) / len(at))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--relax", required=True)
    ap.add_argument("--agpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    test = {r["material_id"]: r for r in json.load(open(a.data))}
    ev = json.load(open(a.eval))["rows"]
    rel = {}
    for p in glob.glob(a.relax):
        for x in open(p):
            x = json.loads(x)
            rel[x["id"]] = x
    agpt = {r["id"]: r for r in json.load(open(a.agpt))["rows"]}
    ids = list(test)
    rows = []
    for r in ev:
        t = test[r["id"]]
        tl, tx = np.array(t["lattice_mat"]), np.array(t["frac_coords"]) % 1
        g_ref = rdf(tl, tx)
        other = test[
            ids[
                (ids.index(r["id"]) + 1 + rng.integers(len(ids) - 1))
                % len(ids)
            ]
        ]
        g_oth = rdf(
            np.array(other["lattice_mat"]), np.array(other["frac_coords"]) % 1
        )
        gas = rng.random(tx.shape)
        g = agpt.get(r["id"], {})
        row = dict(
            id=r["id"],
            formula=t["formula"],
            natoms=len(t["atomic_numbers"]),
            nelem=len(set(t["atomic_numbers"])),
            rho_target=r["rho_target"],
            ok=r["ok"],
            rdf_cos_randglass=float(g_ref @ g_oth),
            rdf_cos_gas=float(g_ref @ rdf(tl, gas)),
            rdf_cos_agpt=g.get("rdf_cos") if g.get("comp_match") else None,
            rho_agpt=g.get("rho_gen") if g.get("comp_match") else None,
            cn_ref=mean_cn(tl, tx, t["atomic_numbers"]),
        )
        if r["ok"]:
            row.update(
                rho_gen=r["rho_gen"],
                dmin=r["dmin"],
                dmin_ref=r["dmin_ref"],
                rdf_cos=r["rdf_cos"],
                cn_gen=mean_cn(
                    np.array(r["lattice"]),
                    np.array(r["frac"]),
                    t["atomic_numbers"],
                ),
            )
        x = rel.get(r["id"], {})
        for k in (
            "e_gen",
            "e_gen_relax",
            "e_ref",
            "rho_gen_relax",
            "conv_gen",
            "steps_gen",
        ):
            row[k] = x.get(k)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows,", len(rel), "relaxed")


if __name__ == "__main__":
    main()
