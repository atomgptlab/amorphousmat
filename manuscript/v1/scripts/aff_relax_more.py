"""Continue an ALIGNN-FF relaxation that stopped at the step limit.

Starts from <src>/POSCAR_relaxed (only read), then runs FIRE + FrechetCellFilter
to fmax 0.05 eV/A for at most --steps more steps (the aff_mq.py settings) and
logs the density every 50 steps, to show whether it was still changing.
Writes <outdir>/<id>/{POSCAR_relaxed,relax.log,density.log,result.json}
(<id> = source folder name without _s<seed>); skips ids that have result.json.

    python aff_relax_more.py --src <run>/<id>_s0 --model <model dir>
        --outdir <dir> [--steps 2000] [--device cuda]
"""

import argparse
import json
import os
import re
import time

import numpy as np

AMU_A3_TO_GCM3 = 1.66053906660


def density(at):
    return AMU_A3_TO_GCM3 * at.get_masses().sum() / at.get_volume()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    src = a.src.rstrip("/")
    gid = re.sub(r"_s\d+$", "", os.path.basename(src))
    out = os.path.join(a.outdir, gid)
    if os.path.exists(os.path.join(out, "result.json")):
        return
    os.makedirs(out, exist_ok=True)

    import torch

    torch.set_num_threads(1)
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize.fire import FIRE

    from alignn.ff.ff import AlignnAtomwiseCalculator

    dev = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    calc = AlignnAtomwiseCalculator(
        path=a.model, model_filename="best_model.pt", stress_wt=1, device=dev
    )
    prev = json.load(open(os.path.join(src, "result.json")))
    at = read(os.path.join(src, "POSCAR_relaxed"), format="vasp")
    at.calc = calc
    flt = FrechetCellFilter(at)

    def fmax_now():
        f = flt.get_forces()
        return float(np.sqrt((f**2).sum(axis=1)).max())

    info = dict(
        id=gid,
        src=src,
        model=os.path.basename(a.model.rstrip("/")),
        device=dev,
        host=os.uname()[1],
        natoms=len(at),
        rho_exp=prev.get("rho_exp"),
        prev_relax_steps=prev.get("relax_steps"),
        prev_rho_relaxed=prev.get("rho_relaxed"),
        rho_start=density(at),
        epot_start=at.get_potential_energy() / len(at),
        fmax_start=fmax_now(),
    )
    t0 = time.time()
    opt = FIRE(flt, logfile=os.path.join(out, "relax.log"))
    dlog = open(os.path.join(out, "density.log"), "w")
    dlog.write("# step rho_g_cm3 epot_eV_atom\n")

    def log():
        k = opt.get_number_of_steps()
        e = at.get_potential_energy() / len(at)
        dlog.write(f"{k} {density(at):.5f} {e:.6f}\n")
        dlog.flush()

    opt.attach(log, interval=50)
    conv = opt.run(fmax=a.fmax, steps=a.steps)
    write(os.path.join(out, "POSCAR_relaxed"), at, format="vasp", direct=True)
    info.update(
        status="done",
        steps=opt.get_number_of_steps(),
        converged=bool(conv),
        fmax_end=fmax_now(),
        rho_end=density(at),
        epot_end=at.get_potential_energy() / len(at),
        drho_pct=100 * (density(at) / info["rho_start"] - 1),
        wall_s=time.time() - t0,
    )
    json.dump(info, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
