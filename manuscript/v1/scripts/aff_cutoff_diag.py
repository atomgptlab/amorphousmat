"""Do the largest ALIGNN-FF forces sit on atoms with a pair at a cutoff?

For each glass (<run dir>/POSCAR_relaxed): atomic forces with the given model,
then the atoms that have a neighbor within --delta of the three-body cutoff
(three_body_cutoff in the model config) or of the pair cutoff (cutoff).
Reports the fraction of all atoms that are such "cutoff atoms" and the
fraction among the top-k force atoms (k = 5% of the atoms, at least 3), and
the largest force on cutoff atoms and on the rest.

    python aff_cutoff_diag.py --model <model dir> --out diag.csv
        [--delta 0.002] [--device cuda] <run dir> [<run dir> ...]
"""

import argparse
import csv
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--delta", type=float, default=0.002)
    p.add_argument("--device", default="cuda")
    p.add_argument("runs", nargs="+")
    a = p.parse_args()

    import torch

    torch.set_num_threads(1)
    from ase.io import read
    from ase.neighborlist import neighbor_list

    from alignn.ff.ff import AlignnAtomwiseCalculator

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    cuts = {"3body": float(cfg["model"].get("three_body_cutoff", cfg.get("three_body_cutoff"))),
            "pair": float(cfg.get("cutoff", cfg["model"].get("cutoff", 5.0)))}
    dev = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    calc = AlignnAtomwiseCalculator(
        path=a.model, model_filename="best_model.pt", stress_wt=1, device=dev
    )
    rows = []
    for run in a.runs:
        run = run.rstrip("/")
        at = read(os.path.join(run, "POSCAR_relaxed"), format="vasp")
        at.calc = calc
        f = np.linalg.norm(at.get_forces(), axis=1)
        n = len(at)
        k = max(3, int(round(0.05 * n)))
        top = np.argsort(f)[::-1][:k]
        i, d = neighbor_list("id", at, max(cuts.values()) + 0.1)
        rec = dict(id=os.path.basename(run), natoms=n, fmax_atoms=float(f.max()))
        for name, rc in cuts.items():
            on = np.zeros(n, bool)
            on[np.unique(i[np.abs(d - rc) < a.delta])] = True
            rec[f"{name}_cut"] = rc
            rec[f"{name}_frac_all"] = float(on.mean())
            rec[f"{name}_frac_top"] = float(on[top].mean())
            rec[f"{name}_fmax_on"] = float(f[on].max()) if on.any() else 0.0
            rec[f"{name}_fmax_off"] = float(f[~on].max()) if (~on).any() else 0.0
        rows.append(rec)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fa = np.mean([r["3body_frac_all"] for r in rows])
    ft = np.mean([r["3body_frac_top"] for r in rows])
    print(f"{len(rows)} glasses ({dev}): atoms with a pair within {a.delta} A of "
          f"{cuts['3body']} A: {fa:.3f} of all atoms, {ft:.3f} of the top-5% force atoms")


if __name__ == "__main__":
    main()
