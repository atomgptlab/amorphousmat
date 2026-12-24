"""Rebuild AIMD melt-quench inputs from the Amorphous-DB OUTCAR/vasprun files.

For each Amorphous-DB/ab-initio_MD/JVASP-*: writes runs/<id>/{INCAR,KPOINTS,
POSCAR,POTCAR} with the original INCAR, Gamma 1x1x1 and the initial
(step-0) structure.
"""

import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

from ase.io import read, write

ROOT = os.path.abspath(sys.argv[1])
POT = os.environ.get("VASP_PP_PATH", "potpaw_PBE")
SRC = os.path.join(ROOT, "Amorphous-DB", "ab-initio_MD")
if not os.path.isdir(SRC):
    zipfile.ZipFile(sys.argv[2]).extractall(ROOT)


def incar_outcar(path):
    tags, on = [], False
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith(" INCAR:"):
                on = True
                continue
            if on:
                m = re.match(r"^\s+([A-Z_0-9]+)\s*=\s*(.+?)\s*$", line)
                if not m:
                    break
                tags.append((m.group(1), m.group(2)))
    seen, out = set(), []
    for k, v in tags:  # echo repeats the INCAR; keep first occurrence
        if k not in seen:
            seen.add(k)
            out.append((k, v))
    return out


def titels(path):
    t = []
    with open(path, errors="ignore") as f:
        for line in f:
            if "TITEL" in line:
                t.append(line.split("=")[1].strip())
            elif t and "POSCAR" in line:
                break
    return t


def incar_vasprun(path):
    out = []
    for ev, el in ET.iterparse(path):
        if el.tag == "incar":
            for i in el:
                v = (i.text or "").strip()
                out.append((i.get("name"), v))
            break
    return out


for jid in sorted(os.listdir(SRC)):
    d = os.path.join(SRC, jid)
    oc, vr = os.path.join(d, "OUTCAR"), os.path.join(d, "vasprun.xml")
    if os.path.exists(oc):
        tags, src = incar_outcar(oc), oc
        atoms = read(oc, index=0)
    elif os.path.exists(vr):
        tags, src = incar_vasprun(vr), vr
        atoms = read(vr, index=0)
    else:
        print(jid, "no OUTCAR/vasprun in this zip part - skipped")
        continue
    run = os.path.join(ROOT, "runs", jid)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "INCAR"), "w") as f:
        for k, v in tags:
            if k in ("NCORE", "NPAR", "KPOINT_BSE"):
                continue
            if v in ("T", "F"):
                v = ".TRUE." if v == "T" else ".FALSE."
            f.write(f"{k} = {v}\n")
    with open(os.path.join(run, "KPOINTS"), "w") as f:
        f.write("Gamma only\n0\nGamma\n1 1 1\n0 0 0\n")
    write(
        os.path.join(run, "POSCAR"),
        atoms,
        format="vasp",
        direct=True,
        sort=False,
    )
    # species in POSCAR order (ase groups consecutive symbols)
    species = []
    for s in atoms.get_chemical_symbols():
        if not species or species[-1] != s:
            species.append(s)
    want = {"Ga": "Ga_d"}
    with open(os.path.join(run, "POTCAR"), "w") as f:
        for s in species:
            f.write(open(os.path.join(POT, want.get(s, s), "POTCAR")).read())
    print(
        jid,
        atoms.get_chemical_formula(),
        len(atoms),
        "from",
        os.path.basename(src),
        "| orig POTCARs:",
        titels(src) or "n/a",
    )
