"""Generate an amorphous structure for a JARVIS crystal with ALIGNN-Inverse.

Takes a JARVIS ID (e.g. JVASP-32, Al2O3), builds a cell with the crystal's
composition sized like the training glasses (<= 80 atoms), and samples
lattice + coordinates from the diffusion model trained on ALIGNN-FF
melt-quench glasses (composition + density -> structure). Prints POSCAR(s).

    python amorphize.py JVASP-32                    # composition only
    python amorphize.py JVASP-32 --density 3.1      # target density, g/cm3
    python amorphize.py JVASP-32 -n 4 --out glasses # 4 samples -> POSCARs

Without --density the model is guided on composition alone and picks the
density itself.
"""

import argparse
import glob
import json
import os
import zipfile
from functools import reduce
from math import gcd

import torch
from jarvis.core.atoms import Atoms
from jarvis.core.specie import Specie
from jarvis.io.vasp.inputs import Poscar

from alignn.inverse.data import make_generation_batch
from alignn.inverse.diffusion import DiffusionSchedule
from alignn.inverse.sample import load_model, sample, to_jarvis_atoms

MODEL_URL = "https://ndownloader.figshare.com/files/73012954"
MODEL = os.environ.get("AMORPHMAT_MODEL", "")
# optional local JARVIS snapshots (jdft_3d-*.json.zip); else jarvis-tools
DATA = sorted(glob.glob(os.environ.get("JARVIS_DFT3D_ZIPS", "")))


def default_model():
    """Figshare checkpoint (doi:10.6084/m9.figshare.35492209), cached."""
    dest = os.path.join(
        os.path.expanduser("~"), ".cache", "amorphousmat", "csp_amorphmat"
    )
    ckpt = os.path.join(dest, "best_model.pt")
    if not os.path.exists(ckpt):
        import urllib.request

        os.makedirs(dest, exist_ok=True)
        zp = os.path.join(dest, "m.zip")
        urllib.request.urlretrieve(MODEL_URL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall(dest)
        os.remove(zp)
    return ckpt


def get_crystal(jid):
    for path in reversed(DATA):  # newest snapshot first
        with zipfile.ZipFile(path) as z:
            for e in json.loads(z.read(z.namelist()[0])):
                if e["jid"] == jid:
                    return Atoms.from_dict(e["atoms"])
    from jarvis.db.figshare import get_jid_data

    return Atoms.from_dict(get_jid_data(jid=jid, dataset="dft_3d")["atoms"])


def glass_composition(atoms, nmax, nmin):
    """Reduced formula repeated to the largest cell with <= nmax atoms."""
    counts = atoms.composition.to_dict()
    g = reduce(gcd, [int(v) for v in counts.values()])
    red = {e: int(v) // g for e, v in counts.items()}
    nfu = sum(red.values())
    k = max(1, nmax // nfu)
    if k * nfu < nmin:
        print(f"# note: {k * nfu} atoms is below the training range")
    z = []
    for e in sorted(red, key=lambda e: Specie(e).Z):
        z += [Specie(e).Z] * (red[e] * k)
    return z, red, k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jid", help="JARVIS ID, e.g. JVASP-32")
    ap.add_argument("--density", type=float, default=None, help="g/cm3")
    ap.add_argument("-n", "--num", type=int, default=1, help="samples")
    ap.add_argument("--natoms", type=int, default=80, help="max atoms")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=None, help="dir to write POSCARs")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cryst = get_crystal(a.jid)
    z, red, k = glass_composition(cryst, a.natoms, 40)
    formula = "".join(f"{e}{v * k}" for e, v in red.items())
    print(
        f"# {a.jid} {cryst.composition.reduced_formula}: crystal "
        f"{cryst.density:.3f} g/cm3 -> glass cell {formula} ({len(z)} "
        f"atoms), target density "
        f"{'none (composition only)' if a.density is None else a.density}"
    )

    model, schedule, norm, cfg = load_model(a.model or default_model(), dev)
    if a.steps != cfg["num_steps"]:
        schedule = DiffusionSchedule(
            num_steps=a.steps,
            sigma_min=cfg["sigma_min"],
            sigma_max=cfg["sigma_max"],
        ).to(dev)
        model.denoiser.num_steps = a.steps
    items = [
        dict(
            material_id=f"{a.jid}_am{i}",
            atomic_numbers=z,
            prop=a.density if a.density is not None else norm.prop_mean,
        )
        for i in range(a.num)
    ]
    batch = make_generation_batch(items, dev)
    active = None if a.density is not None else ["composition"]
    with torch.no_grad():
        out = sample(
            model,
            schedule,
            norm,
            batch,
            guidance=a.guidance,
            active_modalities=active,
        )
    glasses = to_jarvis_atoms(
        out["frac"], out["lattice"], batch["atomic_numbers"], out["natoms"]
    )
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for i, g in enumerate(glasses):
        p = Poscar(g, comment=f"{a.jid}_amorphous_{i} rho={g.density:.3f}")
        print(f"# sample {i}: density {g.density:.3f} g/cm3")
        print(p.to_string())
        if a.out:
            fn = os.path.join(a.out, f"POSCAR_{a.jid}_am{i}")
            p.write_file(fn)
            print(f"# wrote {fn}")


if __name__ == "__main__":
    main()
