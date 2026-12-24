"""Universal-force-field melt-quench + relax benchmark (one task per call).

Identical protocol to alignn_ff_sciglass/aff_mq.py (and the DFT runs):
crystal -> conventional cell repeated to >=9 A per side (60-160 atoms),
Maxwell-Boltzmann at TEBEG (seed), NVT Berendsen (taut 20 fs) linear ramp
TEBEG -> 300 K over 2500 x 2 fs, fixed cell; then FIRE +
FrechetCellFilter, fmax 0.05 eV/A, <=1000 steps. Only the calculator
changes (--model, see CALCS below).

usage: python uff_mq.py --tasks bench110.jsonl --index 17 --model mace-mpa-0
       --outdir runs [--device cuda]
Writes <outdir>/<model>/<id>_s<seed>/{POSCAR_start,POSCAR_quench,
POSCAR_relaxed,md.log,relax.log,result.json}; skips existing result.json.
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
MODELS_DIR = os.environ.get("UFFB_MODELS", os.path.expanduser("~/uffb/models"))


def _mace(name):
    def f(dev):
        from mace.calculators import mace_mp

        return mace_mp(model=name, device=dev, default_dtype="float32")

    return f


def _sevenn(name, modal=None):
    def f(dev):
        from sevenn.calculator import SevenNetCalculator

        kw = {"modal": modal} if modal else {}
        return SevenNetCalculator(name, device=dev, **kw)

    return f


def _orb(fn):
    def f(dev):
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        model = getattr(pretrained, fn)(device=dev, precision="float32-high")
        return ORBCalculator(model, device=dev)

    return f


def _mattersim(ck):
    def f(dev):
        from mattersim.forcefield import MatterSimCalculator

        return MatterSimCalculator(load_path=ck, device=dev)

    return f


def _chgnet(dev):
    from chgnet.model.dynamics import CHGNetCalculator

    return CHGNetCalculator(use_device=dev)


def _nequip(fname):
    def f(dev):
        from nequip.integrations.ase import NequIPCalculator

        return NequIPCalculator.from_compiled_model(
            os.path.join(MODELS_DIR, fname), device=dev
        )

    return f


def _upet(name, version):
    def f(dev):
        from upet.calculator import UPETCalculator

        return UPETCalculator(model=name, version=version, device=dev)

    return f


def _grace(name):
    def f(dev):
        from tensorpotential.calculator import grace_fm

        return grace_fm(name)

    return f


def _matgl(name):
    def f(dev):
        import matgl
        from matgl.ext.ase import PESCalculator

        import torch

        torch.set_default_device(dev)
        pot = matgl.load_model(name).to(dev)
        # matgl defaults to GPa; ASE (FrechetCellFilter) needs eV/A^3
        return PESCalculator(pot, stress_unit="eV/A3")

    return f


def _fairchem(name, task="omat"):
    def f(dev):
        from fairchem.core import FAIRChemCalculator, pretrained_mlip

        pu = pretrained_mlip.get_predict_unit(
            name, inference_settings="single_point", device=dev
        )
        return FAIRChemCalculator(pu, task_name=task)

    return f


def _alignn(path):
    def f(dev):
        from alignn.ff.ff import AlignnAtomwiseCalculator

        return AlignnAtomwiseCalculator(
            path=path, model_filename="best_model.pt", stress_wt=1, device=dev
        )

    return f


CALCS = {
    "mace-mp-0": _mace("medium"),
    "mace-mpa-0": _mace("medium-mpa-0"),
    "mace-omat-0": _mace("medium-omat-0"),
    "chgnet-0.3": _chgnet,
    "sevennet-0": _sevenn("7net-0"),
    "sevennet-l3i5": _sevenn("7net-l3i5"),
    "sevennet-mf-ompa": _sevenn("7net-mf-ompa", "mpa"),
    "orb-v2": _orb("orb_v2"),
    "orb-v3-cons-inf-mpa": _orb("orb_v3_conservative_inf_mpa"),
    "orb-v3-cons-inf-omat": _orb("orb_v3_conservative_inf_omat"),
    "mattersim-1m": _mattersim("MatterSim-v1.0.0-1M.pth"),
    "mattersim-5m": _mattersim("MatterSim-v1.0.0-5M.pth"),
    "nequip-oam-l": _nequip("nequip-oam-l.nequip.pt2"),
    "allegro-oam-l": _nequip("allegro-oam-l.nequip.pt2"),
    "pet-oam-xl": _upet("pet-oam-xl", "1.0.0"),
    "grace-2l-oam": _grace("GRACE-2L-OAM"),
    "grace-1l-oam": _grace("GRACE-1L-OAM"),
    "m3gnet-matpes-pbe": _matgl("M3GNet-PES-MatPES-PBE-2025.2"),
    "tensornet-matpes-pbe": _matgl("TensorNet-PES-MatPES-PBE-2025.3"),
    "nequip-oam-xl": _nequip("nequip-oam-xl.nequip.pt2"),
    "uma-s-1p1": _fairchem("uma-s-1p1"),
    "uma-s-1p2p1": _fairchem("uma-s-1p2p1"),
    "uma-m-1p1": _fairchem("uma-m-1p1"),
}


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
    p.add_argument("--model", required=True, choices=sorted(CALCS))
    p.add_argument("--outdir", default="runs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tebeg", type=float, default=6000.0)
    p.add_argument("--teend", type=float, default=300.0)
    p.add_argument("--nsw", type=int, default=2500)
    p.add_argument("--dt", type=float, default=2.0)
    p.add_argument("--taut", type=float, default=20.0)
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--relax-steps", type=int, default=1000)
    a = p.parse_args()

    task = get_line(a.tasks, a.index)
    out = os.path.join(a.outdir, a.model, f"{task['id']}_s{a.seed}")
    if os.path.exists(os.path.join(out, "result.json")):
        return
    os.makedirs(out, exist_ok=True)

    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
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

    info = {k: v for k, v in task.items() if k != "atoms"}
    info.update(seed=a.seed, model=a.model)
    xtal = Atoms.from_dict(task["atoms"]).get_conventional_atoms
    dims, n = supercell(xtal)
    info.update(supercell=dims, natoms=n, rho_crystal=xtal.density)
    at = xtal.make_supercell_matrix(dims).ase_converter()
    write(os.path.join(out, "POSCAR_start"), at, format="vasp", direct=True)

    t0 = time.time()
    calc = CALCS[a.model](a.device)
    at.calc = calc
    info.update(
        device=a.device,
        tebeg=a.tebeg,
        teend=a.teend,
        nsw=a.nsw,
        dt_fs=a.dt,
        taut_fs=a.taut,
        host=os.uname()[1],
        t_load_s=time.time() - t0,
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
    info["rho_quench"] = float(density(at))

    gl = at.copy()
    gl.calc = calc
    opt = FIRE(FrechetCellFilter(gl), logfile=os.path.join(out, "relax.log"))
    try:
        conv = opt.run(fmax=a.fmax, steps=a.relax_steps)
    except Exception as exc:
        info.update(status="relax_failed", error=str(exc)[:300])
        json.dump(info, open(os.path.join(out, "result.json"), "w"))
        return
    write(os.path.join(out, "POSCAR_relaxed"), gl, format="vasp", direct=True)
    info.update(
        status="done",
        relax_steps=opt.get_number_of_steps(),
        relax_converged=bool(conv),
        rho_relaxed=float(density(gl)),
        epot_relaxed=float(gl.get_potential_energy()) / len(gl),
        wall_s=time.time() - t0,
    )
    json.dump(info, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
