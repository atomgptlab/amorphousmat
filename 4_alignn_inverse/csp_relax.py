"""Fig. 5 data: ALIGNN-FF energies of ALIGNN-Inverse glasses vs references.

For each generated test glass (output of eval_csp.py): ALIGNN-FF
(MatPES-PBE) energy per atom as generated, then after a short FIRE +
FrechetCellFilter relaxation; the same for the reference ALIGNN-FF
melt-quench glass. Writes one JSON line per glass.

    python csp_relax.py --eval eval.json --data test.json \
        --refdir alignn_ff_jarvis/matpes_pbe \
        --model alignn_ff_models/matpes_pbe --shard 0/8 --out relax_0.jsonl
"""

import argparse
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--data", required=True, help="test.json (species)")
    ap.add_argument("--refdir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--fmax", type=float, default=0.05)
    a = ap.parse_args()

    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.io import read
    from ase.optimize.fire import FIRE

    from alignn.ff.ff import AlignnAtomwiseCalculator

    k, n = map(int, a.shard.split("/"))
    rows = [r for r in json.load(open(a.eval))["rows"] if r["ok"]][k::n]
    zs = {
        d["material_id"]: d["atomic_numbers"] for d in json.load(open(a.data))
    }
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["id"] for x in open(a.out)}
    calc = AlignnAtomwiseCalculator(
        path=a.model,
        model_filename="best_model.pt",
        stress_wt=1,
        device="cuda",
    )

    def relax(at):
        at.calc = calc
        e0 = at.get_potential_energy() / len(at)
        opt = FIRE(FrechetCellFilter(at), logfile=None)
        conv = opt.run(fmax=a.fmax, steps=a.steps)
        e1 = at.get_potential_energy() / len(at)
        rho = sum(at.get_masses()) * 1.66053906660 / at.get_volume()
        return e0, e1, rho, bool(conv), opt.nsteps

    fh = open(a.out, "a")
    for r in rows:
        if r["id"] in done:
            continue
        ref = read(os.path.join(a.refdir, r["id"] + "_s0", "POSCAR_relaxed"))
        z = zs[r["id"]]
        gen = Atoms(
            numbers=z,
            cell=np.array(r["lattice"]),
            scaled_positions=np.array(r["frac"]),
            pbc=True,
        )
        out = dict(id=r["id"], natoms=len(z))
        try:
            g = relax(gen)
            out.update(
                e_gen=g[0],
                e_gen_relax=g[1],
                rho_gen_relax=g[2],
                conv_gen=g[3],
                steps_gen=g[4],
            )
        except Exception as e:  # e.g. overlapping atoms
            out.update(error=str(e)[:200])
        ref.calc = calc
        out["e_ref"] = ref.get_potential_energy() / len(ref)
        fh.write(json.dumps(out) + "\n")
        fh.flush()


if __name__ == "__main__":
    main()
