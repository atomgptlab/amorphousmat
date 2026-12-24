"""Stage 3 for ALIGNN-FF glasses: NPT MD (zero pressure) from the relaxed
melt-quench structure, then the same variable-cell FIRE relax.

Mirrors the DFT NPT test (npt_test/setup_npt.sh): 3000 steps x 1.5 fs,
linear temperature ramp TBEG -> TEND, then relax (fmax 0.05 eV/A).
Barostat: ASE Berendsen (isotropic), taup 500 fs.

usage: python npt_stage.py --start <POSCAR_relaxed> --out <dir>
       --tbeg 3000 --tend 300 --seed 0 [--model <dir>]
"""

import argparse
import json
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from ase import units  # noqa: E402
from ase.filters import FrechetCellFilter  # noqa: E402
from ase.io import Trajectory, read, write  # noqa: E402
from ase.md.nptberendsen import NPTBerendsen  # noqa: E402
from ase.md.velocitydistribution import (  # noqa: E402
    MaxwellBoltzmannDistribution,
    Stationary,
)
from ase.optimize.fire import FIRE  # noqa: E402

AMU_A3_TO_GCM3 = 1.66053906660


def density(at):
    return AMU_A3_TO_GCM3 * at.get_masses().sum() / at.get_volume()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="alignn_ff_mptrj")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tbeg", type=float, required=True)
    p.add_argument("--tend", type=float, default=300.0)
    p.add_argument("--nsw", type=int, default=3000)
    p.add_argument("--dt", type=float, default=1.5)
    p.add_argument("--taut", type=float, default=20.0)
    p.add_argument("--taup", type=float, default=500.0)
    p.add_argument("--compress", type=float, default=5e-6)  # 1/bar
    p.add_argument("--fmax", type=float, default=0.05)
    a = p.parse_args()

    import torch
    from alignn.ff.ff import AlignnAtomwiseCalculator

    dev = a.device if torch.cuda.is_available() else "cpu"
    calc = AlignnAtomwiseCalculator(
        path=a.model, model_filename="best_model.pt", stress_wt=1, device=dev
    )
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "npt.log"), "w")
    at = read(a.start)
    at.calc = calc
    info = dict(
        start=a.start,
        model=a.model,
        seed=a.seed,
        natoms=len(at),
        tbeg=a.tbeg,
        tend=a.tend,
        nsw=a.nsw,
        dt_fs=a.dt,
        taup_fs=a.taup,
        compress_per_bar=a.compress,
        rho_start=density(at),
    )
    t0 = time.time()
    MaxwellBoltzmannDistribution(
        at, temperature_K=a.tbeg, rng=np.random.default_rng(a.seed)
    )
    Stationary(at)
    dyn = NPTBerendsen(
        at,
        a.dt * units.fs,
        temperature_K=a.tbeg,
        taut=a.taut * units.fs,
        pressure_au=0.0,
        taup=a.taup * units.fs,
        compressibility_au=a.compress / units.bar,
    )
    traj = Trajectory(os.path.join(a.out, "npt.traj"), "w", at)
    rhos = []

    def step():
        n = dyn.get_number_of_steps()
        x = min(n / a.nsw, 1.0)
        dyn.set_temperature(temperature_K=a.tbeg + (a.tend - a.tbeg) * x)
        rhos.append(density(at))
        if n % 25 == 0:
            e = at.get_potential_energy() / len(at)
            logf.write(
                f"{n} {at.get_temperature():.1f} {e:.5f} {rhos[-1]:.4f}\n"
            )
            logf.flush()
            traj.write(at)
            if not np.isfinite(e):
                raise RuntimeError("non-finite energy")

    dyn.attach(step, interval=1)
    dyn.run(a.nsw)
    traj.close()
    at.wrap()
    write(os.path.join(a.out, "POSCAR_npt"), at, format="vasp", direct=True)
    info["t_npt_s"] = time.time() - t0
    info["rho_npt_last500"] = float(np.mean(rhos[-500:]))
    info["rho_npt_end"] = density(at)

    gl = at.copy()
    gl.calc = calc
    opt = FIRE(FrechetCellFilter(gl), logfile=os.path.join(a.out, "relax.log"))
    conv = opt.run(fmax=a.fmax, steps=1000)
    write(
        os.path.join(a.out, "POSCAR_relaxed"), gl, format="vasp", direct=True
    )
    info.update(
        relax_steps=opt.get_number_of_steps(),
        relax_converged=conv,
        rho_relaxed=density(gl),
        epot_relaxed=gl.get_potential_energy() / len(gl),
        wall_s=time.time() - t0,
    )
    json.dump(
        info,
        open(os.path.join(a.out, "result.json"), "w"),
        indent=1,
        default=str,
    )


if __name__ == "__main__":
    main()
