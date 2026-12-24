"""Sample ALIGNN-Inverse glasses for the test set (composition + density)
and score them like AtomGPT-Inverse: density error, dmin, RDF cosine vs the
ALIGNN-FF glass.

    python eval_csp.py --checkpoint runs/x/best_model.pt \
        --data data/aff80/test.json --out runs/x/eval_test.json

Several copies (e.g. one per GPU) can run at once on the same --out: each
claims chunks of --chunk glasses (mkdir under <out>.claims/), writes them
to <out>.parts/, and whoever finishes the last chunk merges <out>.
Sampling cost grows linearly with the number of structures, so batching
gives no speedup; parallelise over GPUs instead. --merge-only re-merges.
"""

import argparse
import json
import os

import numpy as np
import torch
from alignn.inverse.data import make_generation_batch
from alignn.inverse.diffusion import DiffusionSchedule
from alignn.inverse.sample import load_model, sample

AMU_A3 = 1.66053906660
MASS = [0.0] + [
    float(x)
    for x in (
        "1.008 4.0026 6.94 9.0122 10.81 12.011 14.007 15.999 18.998 20.18 "
        "22.99 24.305 26.982 28.085 30.974 32.06 35.45 39.948 39.098 40.078 "
        "44.956 47.867 50.942 51.996 54.938 55.845 58.933 58.693 63.546 65.38 "
        "69.723 72.63 74.922 78.971 79.904 83.798 85.468 87.62 88.906 91.224 "
        "92.906 95.95 98.0 101.07 102.91 106.42 107.87 112.41 114.82 118.71 "
        "121.76 127.6 126.9 131.29 132.91 137.33 138.91 140.12 140.91 144.24 "
        "145.0 150.36 151.96 157.25 158.93 162.5 164.93 167.26 168.93 173.05 "
        "174.97 178.49 180.95 183.84 186.21 190.23 192.22 195.08 196.97 "
        "200.59 "
        "204.38 207.2 208.98 209.0 210.0 222.0 223.0 226.0 227.0 "
        "232.04 "
        "231.04 238.03 237.0 244.0"
    ).split()
]


def density(lat, z):
    return AMU_A3 * sum(MASS[i] for i in z) / abs(np.linalg.det(lat))


def distances(lat, xyz, rmax=6.0):
    cart = xyz @ lat
    sh = (
        np.array(
            [
                [i, j, k]
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                for k in (-1, 0, 1)
            ]
        )
        @ lat
    )
    d = cart[:, None, None, :] - cart[None, :, None, :] + sh[None, None]
    d = np.linalg.norm(d, axis=-1).ravel()
    return d[(d > 1e-6) & (d < rmax)]


def rdf(lat, xyz, bins=np.linspace(0, 6, 121)):
    h, _ = np.histogram(distances(lat, xyz), bins)
    r = 0.5 * (bins[1:] + bins[:-1])
    g = h / (r**2)
    return g / (np.linalg.norm(g) + 1e-12)


def score(model, schedule, norm, chunk, guidance, dev):
    items = [
        dict(
            material_id=r["material_id"],
            atomic_numbers=r["atomic_numbers"],
            prop=r["target"],
        )
        for r in chunk
    ]
    batch = make_generation_batch(items, dev)
    with torch.no_grad():
        out = sample(model, schedule, norm, batch, guidance=guidance)
    frac = out["frac"].cpu().numpy()
    lats = out["lattice"].cpu().numpy()
    off, rows = 0, []
    for b, r in enumerate(chunk):
        n = len(r["atomic_numbers"])
        gx, gl = frac[off : off + n], lats[b]
        off += n
        tl = np.array(r["lattice_mat"])
        tx = np.array(r["frac_coords"]) % 1.0
        ok = bool(np.isfinite(gl).all() and np.isfinite(gx).all())
        row = dict(id=r["material_id"], rho_target=r["target"], ok=ok)
        if ok:
            row.update(
                rho_gen=float(density(gl, r["atomic_numbers"])),
                dmin=float(distances(gl, gx).min()),
                dmin_ref=float(distances(tl, tx).min()),
                rdf_cos=float(rdf(gl, gx) @ rdf(tl, tx)),
                lattice=gl.tolist(),
                frac=gx.round(5).tolist(),
            )
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32, help="unused (compat)")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, schedule, norm, cfg = load_model(a.checkpoint, dev)
    if a.steps:
        schedule = DiffusionSchedule(
            num_steps=a.steps,
            sigma_min=cfg["sigma_min"],
            sigma_max=cfg["sigma_max"],
        ).to(dev)
        model.denoiser.num_steps = a.steps
    recs = json.load(open(a.data))
    if a.limit > 0:
        recs = recs[: a.limit]
    chunks = [recs[i : i + a.chunk] for i in range(0, len(recs), a.chunk)]
    cdir, pdir = a.out + ".claims", a.out + ".parts"
    os.makedirs(cdir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    for k, chunk in enumerate(chunks):
        if a.merge_only:
            break
        try:
            os.mkdir(os.path.join(cdir, str(k)))
        except FileExistsError:
            continue
        rows = score(model, schedule, norm, chunk, a.guidance, dev)
        tmp = os.path.join(pdir, f"{k}.json.tmp")
        json.dump(rows, open(tmp, "w"))
        os.replace(tmp, os.path.join(pdir, f"{k}.json"))
        print(f"chunk {k + 1}/{len(chunks)} done", flush=True)
    parts = [os.path.join(pdir, f"{k}.json") for k in range(len(chunks))]
    if not all(os.path.exists(p) for p in parts):
        print("other workers still running; exiting without merge")
        return
    rows = [x for p in parts for x in json.load(open(p))]
    ok = [x for x in rows if x["ok"]]
    err = np.array([abs(x["rho_gen"] / x["rho_target"] - 1) * 100 for x in ok])
    rc = np.array([x["rdf_cos"] for x in ok])
    dm = np.array([x["dmin"] for x in ok])
    s = dict(
        n=len(rows),
        valid=len(ok) / len(rows),
        rho_err_median_pct=float(np.median(err)),
        rho_err_lt5=float(np.mean(err < 5)),
        rho_err_lt10=float(np.mean(err < 10)),
        rdf_cos_mean=float(rc.mean()),
        rdf_cos_median=float(np.median(rc)),
        dmin_median=float(np.median(dm)),
        frac_dmin_below_1A=float(np.mean(dm < 1.0)),
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(summary=s, rows=rows), open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    print("=== summary ===")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
