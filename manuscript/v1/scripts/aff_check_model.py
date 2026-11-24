"""Check that an ALIGNN-FF model reproduces the published MatPES-PBE glass energies.

Recomputes the energy of every <root>/alignn_ff_sciglass/matpes_pbe/*_s0/POSCAR_relaxed
and compares it with epot_relaxed in that run's result.json. It also imports
everything the follow-up jobs need (aff_mq.py, aff_relax_more.py), so a broken
environment fails here first. Exit 0 if the 95th percentile of |dE| is below
--tol-p95 and the largest below --tol-max (eV/atom), 3 if not, 4 if CUDA was
requested but is not available. (With the paper's weights on a GB10: median
2e-7, 95th pct 1e-6, max 1.8e-3 eV/atom over 351 glasses; the few outliers are
dense heavy-element glasses with atom pairs at the 3.5 A three-body cutoff. A
different model differs by ~1 eV/atom.)

    python aff_check_model.py <run root> <model dir> <out.csv>
        [--device cuda] [--tol-p95 1e-4] [--tol-max 1e-2] [--limit N]
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tol-p95", type=float, default=1e-4)
    p.add_argument("--tol-max", type=float, default=1e-2)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    import torch

    torch.set_num_threads(1)
    from ase.filters import FrechetCellFilter  # noqa: F401 (used by the relax jobs)
    from ase.io import read
    from ase.md.nvtberendsen import NVTBerendsen  # noqa: F401 (used by aff_mq.py)
    from ase.optimize.fire import FIRE  # noqa: F401
    from jarvis.core.atoms import Atoms  # noqa: F401 (used by aff_mq.py)

    from alignn.ff.ff import AlignnAtomwiseCalculator

    if a.device == "cuda" and not torch.cuda.is_available():
        print("FAIL: CUDA requested but torch.cuda.is_available() is False")
        sys.exit(4)
    calc = AlignnAtomwiseCalculator(
        path=a.model, model_filename="best_model.pt", stress_wt=1, device=a.device
    )
    pat = os.path.join(a.root, "alignn_ff_sciglass/matpes_pbe/*_s0")
    rows = []
    for d in sorted(glob.glob(pat)):
        f, r = os.path.join(d, "POSCAR_relaxed"), os.path.join(d, "result.json")
        if not (os.path.exists(f) and os.path.exists(r)):
            continue
        res = json.load(open(r))
        at = read(f, format="vasp")
        at.calc = calc
        e = at.get_potential_energy() / len(at)
        rows.append(
            dict(
                id=res["id"],
                natoms=len(at),
                e_stored=res["epot_relaxed"],
                e_now=e,
                de=e - res["epot_relaxed"],
            )
        )
        if a.limit and len(rows) >= a.limit:
            break
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    if not rows:
        print("FAIL: no POSCAR_relaxed/result.json pairs under", pat)
        sys.exit(3)
    de = np.abs([r["de"] for r in rows])
    print(
        f"device {a.device}  glasses {len(rows)}  |dE| median {np.median(de):.2e}"
        f"  95th pct {np.percentile(de, 95):.2e}  max {de.max():.2e} eV/atom"
    )
    ok = np.percentile(de, 95) < a.tol_p95 and de.max() < a.tol_max
    print(
        "PASS" if ok else "FAIL",
        f"(95th pct < {a.tol_p95}, max < {a.tol_max} eV/atom); table: {a.out}",
    )
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
