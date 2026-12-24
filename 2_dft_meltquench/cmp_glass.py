"""Compare a new quenched AIMD structure with the original (RDF, CN)."""

import sys
import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list


def rdf(a, rmax=6.0, nb=120):
    i, j, d = neighbor_list("ijd", a, rmax)
    h, e = np.histogram(d, bins=nb, range=(0, rmax))
    r = 0.5 * (e[1:] + e[:-1])
    rho = len(a) / a.get_volume()
    g = h / (len(a) * rho * 4 * np.pi * r**2 * (e[1] - e[0]))
    return r, g


def cn(a, rc):
    i = neighbor_list("i", a, rc)
    return np.bincount(i, minlength=len(a)).mean()


new, old = read(sys.argv[1]), read(sys.argv[2])
rc = float(sys.argv[3])
r, g1 = rdf(new)
_, g0 = rdf(old)
for name, a, g in (("new", new, g1), ("orig", old, g0)):
    k = np.argmax(g)
    print(
        f"{name:5s} {a.get_chemical_formula():8s} V/atom="
        f"{a.get_volume() / len(a):.2f} A3  1st peak r={r[k]:.2f} "
        f"g={g[k]:.2f}  CN(<{rc})={cn(a, rc):.2f}"
    )
print("RDF RMS difference:", round(float(np.sqrt(np.mean((g1 - g0) ** 2))), 3))
