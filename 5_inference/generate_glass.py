"""Generate amorphous structures with the pretrained ALIGNN-Inverse model.

Downloads the AmorphousMat ALIGNN-Inverse checkpoint from Figshare
(doi:10.6084/m9.figshare.35492209), takes a JARVIS-DFT crystal, builds a
cell with the crystal's composition (<= 80 atoms, like the training glasses)
and samples glass structures by reverse diffusion. Writes one POSCAR per
sample and prints its density.

    pip install alignn
    python generate_glass.py                       # Na2Si2O5, JVASP-97820
    python generate_glass.py --jid JVASP-32 -n 4   # Al2O3, 4 samples
    python generate_glass.py --density 2.49        # condition on density

Without --density the model is guided on composition alone and picks the
density itself (the paper's Figure 4). A GPU is used if available; on a
CPU one 72-atom glass takes about 6 min (1000 steps).
"""

import argparse
import os
import urllib.request
import zipfile
from functools import reduce
from math import gcd

import torch
from jarvis.core.atoms import Atoms
from jarvis.core.specie import Specie
from jarvis.db.figshare import get_jid_data
from jarvis.io.vasp.inputs import Poscar

from alignn.inverse.data import make_generation_batch
from alignn.inverse.diffusion import DiffusionSchedule
from alignn.inverse.sample import load_model, sample, to_jarvis_atoms

MODEL_URL = "https://ndownloader.figshare.com/files/73012954"
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "amorphousmat")


def get_model(cache=CACHE):
    """Download and unpack the checkpoint once; return best_model.pt."""
    dest = os.path.join(cache, "csp_amorphmat")
    ckpt = os.path.join(dest, "best_model.pt")
    if not os.path.exists(ckpt):
        os.makedirs(dest, exist_ok=True)
        zp = os.path.join(dest, "csp_amorphmat.zip")
        print(f"# downloading model from {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall(dest)
        os.remove(zp)
    return ckpt


def glass_composition(atoms, nmax=80):
    """Reduced formula repeated to the largest cell with <= nmax atoms."""
    counts = atoms.composition.to_dict()
    g = reduce(gcd, [int(v) for v in counts.values()])
    red = {e: int(v) // g for e, v in counts.items()}
    k = max(1, nmax // sum(red.values()))
    z = []
    for e in sorted(red, key=lambda e: Specie(e).Z):
        z += [Specie(e).Z] * (red[e] * k)
    return z, red, k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jid", default="JVASP-97820", help="JARVIS-DFT ID")
    ap.add_argument("-n", "--num", type=int, default=1, help="samples")
    ap.add_argument("--density", type=float, default=None, help="g/cm3")
    ap.add_argument("--natoms", type=int, default=80, help="max atoms")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="generated")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cryst = Atoms.from_dict(get_jid_data(jid=a.jid, dataset="dft_3d")["atoms"])
    z, red, k = glass_composition(cryst, a.natoms)
    formula = "".join(f"{e}{v * k}" for e, v in red.items())
    print(
        f"# {a.jid} {cryst.composition.reduced_formula}: crystal "
        f"{cryst.density:.3f} g/cm3 -> glass cell {formula} ({len(z)} atoms)"
    )

    model, schedule, norm, cfg = load_model(get_model(), dev)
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
    os.makedirs(a.out, exist_ok=True)
    for i, g in enumerate(glasses):
        fn = os.path.join(a.out, f"POSCAR_{a.jid}_am{i}")
        Poscar(g, comment=f"{a.jid} glass {i} rho={g.density:.3f}").write_file(
            fn
        )
        print(
            f"sample {i}: {g.num_atoms} atoms, {g.density:.3f} g/cm3 -> {fn}"
        )


if __name__ == "__main__":
    main()
