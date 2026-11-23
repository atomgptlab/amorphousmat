"""Fig. 3 data: local structure of DFT vs ALIGNN-FF SciGlass glasses.

For every composition with both a relaxed DFT glass
(sciglass/runs/<id>/relax/CONTCAR) and an ALIGNN-FF glass
(alignn_ff_sciglass/matpes_pbe/<id>_s0/POSCAR_relaxed), and for the
starting crystal supercell (sciglass/runs/<id>/POSCAR), computes:
  - partial pair distribution functions g_ab(r), 0-8 A
  - mean coordination number of each species: neighbors within 1.25 x
    the sum of covalent radii, counting only cation-anion pairs when the
    glass has both (anions: N O F S Cl Se Br I, and Te unless the glass
    contains O or F, where Te is a cation)
  - bond-angle distribution (angles at each atom between neighbours)
  - total-RDF similarity to the DFT glass (cosine, Wright R factor)

    python structure_dft_vs_aff.py <outfile.json>     (in AMORPH_ROOT)
"""

import glob
import itertools
import json
import os
import sys

import numpy as np
from ase.data import covalent_radii
from ase.io import read
from ase.neighborlist import neighbor_list

A = os.environ.get("AMORPH_ROOT", ".")
RMAX, DR = 8.0, 0.05
EDGES = np.arange(0, RMAX + DR / 2, DR)
R = 0.5 * (EDGES[1:] + EDGES[:-1])
ABINS = np.linspace(0, 180, 91)
ANIONS = {"N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"}


def smooth(y, sigma=0.04):
    """Gaussian smoothing with an odd-length kernel centered on a bin.

    (An even-length kernel shifts the curve by half a bin, 0.025 A.)"""
    n = int(np.ceil(4 * sigma / DR))
    x = np.arange(-n, n + 1) * DR
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return np.convolve(y, k / k.sum(), mode="same")


def analyse(at):
    sym = np.array(at.get_chemical_symbols())
    els = sorted(set(sym), key=lambda e: at.numbers[list(sym).index(e)])
    vol = at.get_volume()
    i, j, d, D = neighbor_list("ijdD", at, RMAX)
    gr = {}
    for a, b in itertools.combinations_with_replacement(els, 2):
        na, nb = (sym == a).sum(), (sym == b).sum()
        m = (sym[i] == a) & (sym[j] == b)
        h, _ = np.histogram(d[m], EDGES)
        shell = 4 * np.pi * R**2 * DR
        gr[f"{a}-{b}"] = smooth(h * vol / (na * nb * shell)).tolist()
    h, _ = np.histogram(d, EDGES)
    n = len(at)
    gtot = smooth(h * vol / (n * n * 4 * np.pi * R**2 * DR))
    # coordination within 1.25 x covalent-radius sum
    rc = 1.25 * (covalent_radii[at.numbers[i]] + covalent_radii[at.numbers[j]])
    b = d < rc
    anion = np.isin(sym, list(ANIONS))
    if np.isin(sym, ["O", "F"]).any():
        anion &= sym != "Te"  # Te is a cation in tellurites (TeO2, Zn tellurite)
    if anion.any() and not anion.all():
        b &= anion[i] != anion[j]  # cation-anion bonds only
    cnt = np.bincount(i[b], minlength=n)
    cn = {e: float(cnt[sym == e].mean()) for e in els}
    # bond angles
    vec = D[b]
    ib = i[b]
    ang = []
    for c in range(n):
        v = vec[ib == c]
        if len(v) < 2:
            continue
        u = v / np.linalg.norm(v, axis=1)[:, None]
        cosv = np.clip(u @ u.T, -1, 1)[np.triu_indices(len(u), 1)]
        ang.extend(np.degrees(np.arccos(cosv)))
    ad, _ = np.histogram(ang, ABINS, density=True)
    rho = sum(at.get_masses()) * 1.66053906660 / vol
    return dict(gr=gr, gtot=gtot.tolist(), cn=cn, adf=ad.tolist(), rho=rho)


def similarity(g1, g2):
    g1, g2 = np.array(g1), np.array(g2)
    m = R > 1.0
    cos = float(g1[m] @ g2[m] / np.linalg.norm(g1[m]) / np.linalg.norm(g2[m]))
    rf = float(np.sqrt(((g1[m] - g2[m]) ** 2).sum() / (g1[m] ** 2).sum()))
    return cos, rf


def main():
    out = []
    for d in sorted(glob.glob(f"{A}/sciglass/runs/*/")):
        gid = os.path.basename(d.rstrip("/"))
        fd = d + "relax/CONTCAR"
        fa = f"{A}/alignn_ff_sciglass/matpes_pbe/{gid}_s0/POSCAR_relaxed"
        if not (
            os.path.exists(d + "relax/wall_time.txt") and os.path.exists(fa)
        ):
            continue
        meta = json.load(open(d + "meta.json"))
        rec = dict(
            id=gid,
            formula=meta["formula"],
            jid=meta["jid"],
            rho_exp=float(meta["rho_median"]),
        )
        for k, f in (("dft", fd), ("aff", fa), ("crystal", d + "POSCAR")):
            at = read(f, format="vasp")
            rec[k] = analyse(at)
            rec[k]["natoms"] = len(at)
        for k in ("aff", "crystal"):
            c, rf = similarity(rec["dft"]["gtot"], rec[k]["gtot"])
            rec[k].update(cos_vs_dft=c, rfac_vs_dft=rf)
        out.append(rec)
        print(
            gid,
            round(rec["aff"]["cos_vs_dft"], 3),
            round(rec["crystal"]["cos_vs_dft"], 3),
            flush=True,
        )
    json.dump(
        dict(
            r=R.tolist(),
            angle=(0.5 * (ABINS[1:] + ABINS[:-1])).tolist(),
            glasses=out,
        ),
        open(sys.argv[1], "w"),
    )
    print(len(out), "glasses")


if __name__ == "__main__":
    main()
