"""Build DFT melt-quench inputs for SciGlass glasses matched to JARVIS.

Same protocol as dft-md (Amorphous-DB AIMD INCAR): OptB88vdW, Nose NVT,
TEBEG 6000 -> 300 K over 2500 x 2 fs, fixed cell, Gamma point, JARVIS
converged ENCUT and JARVIS POTCAR choice. Start: conventional JARVIS crystal
repeated to ~>=9 A per side (60-160 atoms).

usage: python prep_sciglass.py sciglass_jarvis_matches.csv dft_3d.json runs
"""

import csv
import json
import math
import os
import sys

import jarvis.io.vasp.inputs as jvi
from jarvis.core.atoms import Atoms
from jarvis.io.vasp.inputs import Poscar

MATCHES, DFT3D, OUT = sys.argv[1:4]
MIN_MEAS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
MAX_IQR = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0  # (q3-q1)/med
ENCUT_CAP = int(sys.argv[6]) if len(sys.argv) > 6 else 99999
# no spin polarization in this INCAR: skip magnetic transition metals
MAGNETIC = {"Fe", "Co", "Ni", "Mn", "Cr", "Cu"}
POT = os.environ.get("VASP_PP_PATH", "potpaw_PBE")
SKIP = {"O2Si"}  # already in dft-md (JVASP-41)
# tetrahedral glass: start from quartz-like GeO2 (as SiO2 JVASP-41)
OVERRIDE = {"GeO2": "JVASP-7992"}
POTMAP = json.load(
    open(os.path.join(os.path.dirname(jvi.__file__), "default_potcars.json"))
)
INCAR = """PREC = Low
ENCUT = {encut}
GGA = BO
PARAM1 = 0.1833333333
PARAM2 = 0.22
LUSE_VDW = .TRUE.
AGGAC = 0.0
ISMEAR = 0
SIGMA = 0.1
IBRION = 0
MDALGO = 2
SMASS = 1.0
ISIF = 2
ISYM = 0
TEBEG = 6000
TEEND = 300
NSW = 2500
POTIM = 2.0
ALGO = VeryFast
LREAL = Auto
EDIFF = 1E-4
NELM = 400
ISTART = 0
ICHARG = 2
LCHARG = .FALSE.
LWAVE = .FALSE.
LVTOT = .FALSE.
LVHAR = .FALSE.
"""


def supercell(at):
    for target in (9.0, 8.0, 7.0, 6.0):
        dims = [max(1, math.ceil(target / L)) for L in at.lattice.abc]
        n = at.num_atoms * dims[0] * dims[1] * dims[2]
        while n < 60:
            i = min(range(3), key=lambda k: at.lattice.abc[k] * dims[k])
            dims[i] += 1
            n = at.num_atoms * dims[0] * dims[1] * dims[2]
        if n <= 160:
            return dims, n
    return dims, n


jv = {e["jid"]: e for e in json.load(open(DFT3D))}
os.makedirs(OUT, exist_ok=True)
summary = []
for r in csv.DictReader(open(MATCHES)):
    if int(r["n_meas"]) < MIN_MEAS or r["formula"] in SKIP:
        continue
    iqr = float(r["rho_q3"]) - float(r["rho_q1"])
    if iqr / float(r["rho_median"]) > MAX_IQR:
        continue
    r["jid"] = OVERRIDE.get(r["formula"], r["jid"])
    e = jv[r["jid"]]
    if MAGNETIC & set(e["atoms"]["elements"]):
        continue
    at = Atoms.from_dict(e["atoms"]).get_conventional_atoms
    dims, n = supercell(at)
    sc = at.make_supercell_matrix(dims)
    encut = e.get("encut")
    encut = int(encut) if isinstance(encut, (int, float)) else 700
    encut = min(encut, ENCUT_CAP)
    name = f"{r['formula']}_{r['jid']}"
    if os.path.exists(os.path.join(OUT, name, "POSCAR")):
        continue
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    pos = Poscar(sc)
    pos.comment = name
    pos.write_file(os.path.join(d, "POSCAR"))
    species = []
    for s in sc.elements:
        if s not in species:
            species.append(s)
    order = open(os.path.join(d, "POSCAR")).read().splitlines()[5].split()
    with open(os.path.join(d, "POTCAR"), "w") as f:
        for s in order:
            f.write(open(os.path.join(POT, POTMAP.get(s, s), "POTCAR")).read())
    open(os.path.join(d, "INCAR"), "w").write(INCAR.format(encut=encut))
    open(os.path.join(d, "KPOINTS"), "w").write(
        "Gamma only\n0\nGamma\n1 1 1\n0 0 0\n"
    )
    meta = dict(
        r,
        supercell=dims,
        natoms=n,
        encut_used=encut,
        rho_start=round(sc.density, 3),
        potcars=[POTMAP.get(s, s) for s in order],
    )
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    summary.append(meta)
    print(
        f"{name:26s} N={n:4d} dims={dims} ENCUT={encut:5d} "
        f"rho_crys={sc.density:.2f} rho_glass_exp={r['rho_median']} "
        f"pot={meta['potcars']}"
    )
print("systems:", len(summary))
