"""Fig. 6 data: ALIGNN-Inverse glasses generated from JARVIS crystals.

For each JARVIS ID, the crystal's composition is repeated to <= 80 atoms
and N glasses are sampled from composition alone (the model picks the
density). Also times sampling for batches of 1, 8 and 64 structures.

    python csp_showcase.py --model csp.pt --out data/csp_showcase.json \
        JVASP-32:- JVASP-41:2.202 JVASP-151354:4.600 JVASP-97820:2.491

Each positional argument is JID:experimental_density ("-" if unknown).
Needs alignn (develop, alignn.inverse) on PYTHONPATH and a GPU.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amorphize import get_crystal, glass_composition  # noqa: E402
from alignn.inverse.data import make_generation_batch  # noqa: E402
from alignn.inverse.sample import (  # noqa: E402
    load_model,
    sample,
    to_jarvis_atoms,
)


def generate(model, schedule, norm, z, n, guidance, dev):
    items = [
        dict(material_id=f"g{i}", atomic_numbers=z, prop=norm.prop_mean)
        for i in range(n)
    ]
    batch = make_generation_batch(items, dev)
    with torch.no_grad():
        out = sample(
            model,
            schedule,
            norm,
            batch,
            guidance=guidance,
            active_modalities=["composition"],
        )
    return to_jarvis_atoms(
        out["frac"], out["lattice"], batch["atomic_numbers"], out["natoms"]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="JID:rho_exp")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", "--num", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--timing", default="1,8,64", help="batch sizes to time ('' = none)"
    )
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, schedule, norm, cfg = load_model(a.model, dev)
    t_load = time.time() - t0
    res = dict(num_steps=cfg["num_steps"], t_load_s=t_load, glasses=[])
    for t in a.targets:
        jid, rexp = t.split(":")
        cryst = get_crystal(jid)
        z, red, k = glass_composition(cryst, 80, 40)
        gl = generate(model, schedule, norm, z, a.num, a.guidance, dev)
        res["glasses"].append(
            dict(
                jid=jid,
                formula=cryst.composition.reduced_formula,
                rho_crystal=cryst.density,
                rho_exp=None if rexp == "-" else float(rexp),
                crystal=cryst.to_dict(),
                samples=[g.to_dict() for g in gl],
                rho_samples=[g.density for g in gl],
            )
        )
        print(jid, red, [round(g.density, 3) for g in gl], flush=True)
    # timing on the first composition (1000-step reverse diffusion)
    z = glass_composition(get_crystal(a.targets[0].split(":")[0]), 80, 40)[0]
    timing = []
    generate(model, schedule, norm, z, 1, a.guidance, dev)  # warm-up
    for n in [int(x) for x in a.timing.split(",") if x]:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        generate(model, schedule, norm, z, n, a.guidance, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        timing.append(dict(batch=n, natoms=len(z), t_s=dt, t_per_s=dt / n))
        print("timing", timing[-1], flush=True)
    res["timing"] = timing
    res["device"] = (
        torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
