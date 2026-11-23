"""ALIGNN-FF melt-quench using the same protocol as the DFT AIMD runs.

Matches dft-md/runs/<jid>: same starting POSCAR (step 0 of the original AIMD),
fixed cell, linear thermostat ramp TEBEG -> 300 K over 2500 steps of 2 fs
(NVT; Berendsen here, Nose in VASP), then a 0 K variable-cell relax
(FIRE + ExpCellFilter, fmax 0.05 eV/A; DFT relax used EDIFFG=-0.01).

usage: python mq_dftmatch.py --jid JVASP-1002 --model <dir|default>
       --seed 0 --outdir runs
"""

import argparse
import json
import os
import re
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from ase import units  # noqa: E402
from ase.filters import FrechetCellFilter  # noqa: E402
from ase.io import Trajectory, read, write  # noqa: E402
from ase.md.nvtberendsen import NVTBerendsen  # noqa: E402
from ase.md.velocitydistribution import (  # noqa: E402
    MaxwellBoltzmannDistribution,
    Stationary,
)
from ase.optimize.fire import FIRE  # noqa: E402

DFT = os.environ.get("AFF_DFT", "dft-md/runs")
AMU_A3_TO_GCM3 = 1.66053906660


def density(at):
    return AMU_A3_TO_GCM3 * at.get_masses().sum() / at.get_volume()


def incar(jid, key, default):
    for line in open(os.path.join(DFT, jid, "INCAR")):
        m = re.match(r"\s*%s\s*=\s*([-0-9.Ee+]+)" % key, line)
        if m:
            return float(m.group(1))
    return default


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jid", required=True)
    p.add_argument("--model", default="default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="runs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dt", type=float, default=2.0)
    p.add_argument("--taut", type=float, default=20.0)
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--n-hold", type=int, default=0)  # steps at TEBEG
    p.add_argument("--nsw", type=int, default=0)  # 0: NSW from INCAR
    a = p.parse_args()
    if os.path.exists(os.path.join(a.outdir, f"skip_s{a.seed}")):
        print("skip: seed", a.seed, "disabled for", a.outdir)
        return

    import torch
    from alignn.ff.ff import AlignnAtomwiseCalculator

    dev = a.device if torch.cuda.is_available() else "cpu"
    if a.model == "default":
        calc = AlignnAtomwiseCalculator(device=dev)
    else:
        calc = AlignnAtomwiseCalculator(
            path=a.model,
            model_filename="best_model.pt",
            stress_wt=1,
            device=dev,
        )
    tbeg = incar(a.jid, "TEBEG", 6000.0)
    tend = incar(a.jid, "TEEND", 300.0)
    nsw = a.nsw or int(incar(a.jid, "NSW", 2500))

    out = os.path.join(a.outdir, f"{a.jid}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "md.log"), "w")
    at = read(os.path.join(DFT, a.jid, "POSCAR"))
    at.calc = calc
    info = dict(
        jid=a.jid,
        seed=a.seed,
        model=a.model,
        device=dev,
        natoms=len(at),
        tebeg=tbeg,
        teend=tend,
        nsw=nsw,
        dt_fs=a.dt,
        taut_fs=a.taut,
        n_hold=a.n_hold,
        rho_start=density(at),
    )
    t0 = time.time()

    MaxwellBoltzmannDistribution(
        at, temperature_K=tbeg, rng=np.random.default_rng(a.seed)
    )
    Stationary(at)
    dyn = NVTBerendsen(
        at, a.dt * units.fs, temperature_K=tbeg, taut=a.taut * units.fs
    )
    traj = Trajectory(os.path.join(out, "md.traj"), "w", at)

    def step():
        n = dyn.get_number_of_steps()
        x = min(max(n - a.n_hold, 0) / nsw, 1.0)
        dyn.set_temperature(temperature_K=tbeg + (tend - tbeg) * x)
        at.wrap()
        if n % 25 == 0:
            e = at.get_potential_energy() / len(at)
            logf.write(f"{n} {at.get_temperature():.1f} {e:.5f}\n")
            logf.flush()
            traj.write(at)
            if not np.isfinite(e):
                raise RuntimeError("non-finite energy")

    dyn.attach(step, interval=1)
    dyn.run(a.n_hold + nsw)
    traj.close()
    info["t_md_s"] = time.time() - t0
    write(os.path.join(out, "POSCAR_quench"), at, format="vasp", direct=True)
    info["epot_quench"] = at.get_potential_energy() / len(at)
    info["T_final"] = at.get_temperature()

    gl = at.copy()
    gl.calc = calc
    opt = FIRE(FrechetCellFilter(gl), logfile=os.path.join(out, "relax.log"))
    conv = opt.run(fmax=a.fmax, steps=1000)
    write(os.path.join(out, "POSCAR_relaxed"), gl, format="vasp", direct=True)
    info.update(
        relax_steps=opt.get_number_of_steps(),
        relax_converged=conv,
        rho_relaxed=density(gl),
        epot_relaxed=gl.get_potential_energy() / len(gl),
        wall_s=time.time() - t0,
    )
    json.dump(
        info,
        open(os.path.join(out, "result.json"), "w"),
        indent=1,
        default=str,
    )
    logf.write(
        f"# done rho_relaxed={info['rho_relaxed']:.4f} "
        f"wall={info['wall_s']:.0f}s\n"
    )


if __name__ == "__main__":
    main()
