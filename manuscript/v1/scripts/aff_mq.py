"""ALIGNN-FF melt-quench + relax for one task of a task list.

Protocol as in the DFT runs (dftmatch): crystal -> conventional cell
repeated to >=9 A per side (60-160 atoms), Maxwell-Boltzmann at TEBEG,
NVT Berendsen (taut 20 fs) linear ramp TEBEG -> 300 K over 2500 x 2 fs,
fixed cell; then FIRE + FrechetCellFilter, fmax 0.05 eV/A, <=1000 steps.

tasks file: JSON lines {"id": str, "atoms": <jarvis Atoms dict>, ...}
usage: python aff_mq.py --tasks tasks.jsonl --index 17 --seed 0
       --model <model dir> --outdir runs [--device cpu] [--dims 1,3,2]
--dims sets the supercell of the conventional cell instead (size tests); the
folder is then <id>_<a>x<b>x<c>_s<seed>, and --max-atoms may need raising.
Writes <outdir>/<id>_s<seed>/{POSCAR_start,POSCAR_quench,POSCAR_relaxed,
md.log,relax.log,result.json}. Skips tasks with an existing result.json.
"""

import argparse
import json
import math
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

AMU_A3_TO_GCM3 = 1.66053906660


def density(at):
    return AMU_A3_TO_GCM3 * at.get_masses().sum() / at.get_volume()


def supercell(at):
    abc = at.lattice.abc
    for target in (9.0, 8.0, 7.0, 6.0):
        dims = [max(1, math.ceil(target / L)) for L in abc]
        n = at.num_atoms * dims[0] * dims[1] * dims[2]
        while n < 60:
            i = min(range(3), key=lambda k: abc[k] * dims[k])
            dims[i] += 1
            n = at.num_atoms * dims[0] * dims[1] * dims[2]
        if n <= 160:
            return dims, n
    return dims, n


def get_line(path, index):
    with open(path) as f:
        for i, line in enumerate(f):
            if i == index:
                return json.loads(line)
    raise IndexError(index)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", required=True)
    p.add_argument("--outdir", default="runs")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tebeg", type=float, default=6000.0)
    p.add_argument("--teend", type=float, default=300.0)
    p.add_argument("--nsw", type=int, default=2500)
    p.add_argument("--dt", type=float, default=2.0)
    p.add_argument("--taut", type=float, default=20.0)
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--relax-steps", type=int, default=1000)
    p.add_argument("--max-atoms", type=int, default=400)
    p.add_argument("--dims", default=None)
    a = p.parse_args()

    task = get_line(a.tasks, a.index)
    tag = "_" + a.dims.replace(",", "x") if a.dims else ""
    out = os.path.join(a.outdir, f"{task['id']}{tag}_s{a.seed}")
    if os.path.exists(os.path.join(out, "result.json")):
        return
    os.makedirs(out, exist_ok=True)

    import torch

    torch.set_num_threads(1)
    from ase import units
    from ase.filters import FrechetCellFilter
    from ase.io import write
    from ase.md.nvtberendsen import NVTBerendsen
    from ase.md.velocitydistribution import (
        MaxwellBoltzmannDistribution,
        Stationary,
    )
    from ase.optimize.fire import FIRE
    from jarvis.core.atoms import Atoms

    from alignn.ff.ff import AlignnAtomwiseCalculator

    info = {k: v for k, v in task.items() if k != "atoms"}
    info.update(seed=a.seed, model=os.path.basename(a.model.rstrip("/")))
    xtal = Atoms.from_dict(task["atoms"]).get_conventional_atoms
    dims, n = supercell(xtal)
    if a.dims:
        dims = [int(x) for x in a.dims.split(",")]
        n = xtal.num_atoms * dims[0] * dims[1] * dims[2]
    info.update(supercell=dims, natoms=n, rho_crystal=xtal.density)
    if n > a.max_atoms:
        info["status"] = "skipped_too_large"
        json.dump(info, open(os.path.join(out, "result.json"), "w"))
        return
    at = xtal.make_supercell_matrix(dims).ase_converter()
    write(os.path.join(out, "POSCAR_start"), at, format="vasp", direct=True)

    dev = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    calc = AlignnAtomwiseCalculator(
        path=a.model, model_filename="best_model.pt", stress_wt=1, device=dev
    )
    at.calc = calc
    info.update(
        device=dev,
        tebeg=a.tebeg,
        teend=a.teend,
        nsw=a.nsw,
        dt_fs=a.dt,
        taut_fs=a.taut,
        host=os.uname()[1],
    )
    t0 = time.time()
    logf = open(os.path.join(out, "md.log"), "w")
    MaxwellBoltzmannDistribution(
        at, temperature_K=a.tebeg, rng=np.random.default_rng(a.seed)
    )
    Stationary(at)
    dyn = NVTBerendsen(
        at, a.dt * units.fs, temperature_K=a.tebeg, taut=a.taut * units.fs
    )

    def step():
        k = dyn.get_number_of_steps()
        x = min(k / a.nsw, 1.0)
        dyn.set_temperature(temperature_K=a.tebeg + (a.teend - a.tebeg) * x)
        at.wrap()
        if k % 50 == 0:
            e = at.get_potential_energy() / len(at)
            logf.write(f"{k} {at.get_temperature():.1f} {e:.5f}\n")
            logf.flush()
            if not np.isfinite(e):
                raise RuntimeError("non-finite energy")

    dyn.attach(step, interval=1)
    try:
        dyn.run(a.nsw)
    except Exception as exc:  # record and stop this task only
        info.update(status="md_failed", error=str(exc)[:300])
        json.dump(info, open(os.path.join(out, "result.json"), "w"))
        return
    info["t_md_s"] = time.time() - t0
    write(os.path.join(out, "POSCAR_quench"), at, format="vasp", direct=True)
    info["rho_quench"] = density(at)

    gl = at.copy()
    gl.calc = calc
    opt = FIRE(FrechetCellFilter(gl), logfile=os.path.join(out, "relax.log"))
    conv = opt.run(fmax=a.fmax, steps=a.relax_steps)
    write(os.path.join(out, "POSCAR_relaxed"), gl, format="vasp", direct=True)
    info.update(
        status="done",
        relax_steps=opt.get_number_of_steps(),
        relax_converged=bool(conv),
        rho_relaxed=density(gl),
        epot_relaxed=gl.get_potential_energy() / len(gl),
        wall_s=time.time() - t0,
    )
    json.dump(info, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
