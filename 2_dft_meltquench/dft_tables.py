"""Build LaTeX tables of DFT glass densities (reproduction + SciGlass).

Run in the amorph folder: python3 dft_tables.py <outdir>
Writes tab_repro_dft.tex, tab_sciglass.tex, sciglass_stats.json and
sciglass_dft.csv. Standard library only.
"""

import csv
import datetime
import glob
import io
import json
import os
import re
import statistics
import sys
import zipfile
from collections import defaultdict
from functools import reduce
from math import gcd

A = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
# Only SciGlass runs melted from this temperature are tabulated (6000 K;
# a 4000 K variant left some refractory oxides crystalline).
MELT_T = os.environ.get("MELT_T", "6000")
# Data freeze: only runs whose relaxation finished before this local time.
CUTOFF = os.environ.get("CUTOFF", "2026-12-24T13:45")  # paper set: 110
CUT_TS = datetime.datetime.fromisoformat(CUTOFF).timestamp() if CUTOFF else 0


def before_cutoff(path):
    return not CUT_TS or os.path.getmtime(path) < CUT_TS


def melt_t(d):
    m = re.search(r"^TEBEG\s*=\s*(\d+)", open(d + "INCAR").read(), re.M)
    return m.group(1) if m else None


M = dict(
    H=1.008,
    Li=6.94,
    Be=9.012,
    B=10.81,
    C=12.011,
    N=14.007,
    O=15.999,
    F=18.998,
    Na=22.99,
    Mg=24.305,
    Al=26.982,
    Si=28.085,
    P=30.974,
    S=32.06,
    Cl=35.45,
    K=39.098,
    Ca=40.078,
    Sc=44.956,
    Ti=47.867,
    V=50.942,
    Cr=51.996,
    Mn=54.938,
    Fe=55.845,
    Co=58.933,
    Ni=58.693,
    Cu=63.546,
    Zn=65.38,
    Ga=69.723,
    Ge=72.63,
    As=74.922,
    Se=78.971,
    Br=79.904,
    Rb=85.468,
    Sr=87.62,
    Y=88.906,
    Zr=91.224,
    Nb=92.906,
    Mo=95.95,
    Ag=107.87,
    Cd=112.41,
    In=114.82,
    Sn=118.71,
    Sb=121.76,
    Te=127.6,
    I=126.9,
    Cs=132.91,
    Ba=137.33,
    La=138.91,
    Ce=140.12,
    Nd=144.24,
    Gd=157.25,
    Pr=140.91,
    Sm=150.36,
    Eu=151.96,
    Tb=158.93,
    Dy=162.5,
    Ho=164.93,
    Er=167.26,
    Tm=168.93,
    Yb=173.05,
    Lu=174.97,
    Ru=101.07,
    Rh=102.91,
    Pd=106.42,
    Re=186.21,
    Os=190.23,
    Ir=192.22,
    Pt=195.08,
    Au=196.97,
    Hg=200.59,
    Hf=178.49,
    Ta=180.95,
    W=183.84,
    Tl=204.38,
    Pb=207.2,
    Bi=208.98,
)
SYM = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn "
    "Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U"
).split()


def rho(p):
    L = open(p).read().split("\n")
    s = float(L[1])
    a, b, c = [[float(x) * s for x in L[i].split()[:3]] for i in (2, 3, 4)]
    vol = abs(
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    el = [e.split("/")[0].split("_")[0] for e in L[5].split()]
    n = [int(x) for x in L[6].split()]
    return sum(M[e] * k for e, k in zip(el, n)) / vol * 1.66054, sum(n)


def nsteps(p, key):
    try:
        return sum(key in ln for ln in open(p))
    except OSError:
        return None


def tex_formula(f):
    return re.sub(r"(\d+)", r"$_{\1}$", f)


def key_from_counts(c):
    g = reduce(gcd, c.values())
    return "".join(
        f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in sorted(c)
    )


def sciglass_tg():
    """Median experimental Tg (K) per reduced composition."""
    csv.field_size_limit(10**9)
    D = os.path.join(A, "sciglass", "data")

    def rows(name):
        z = zipfile.ZipFile(f"{D}/{name}.csv.zip")
        f = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")
        return csv.DictReader(f, delimiter="\t")

    tg = {}
    for r in rows("SciGK"):
        try:
            x = float(r.get("TG", ""))
        except ValueError:
            continue
        if -150 < x < 2000:  # deg C
            tg[(r["KOD"], r["GLASNO"])] = x + 273.15
    out = defaultdict(list)
    for r in rows("AtMol"):
        k = (r["Kod"], r["GlasNo"])
        if k not in tg:
            continue
        el = {}
        for z, v in r.items():
            if z in ("Kod", "GlasNo") or not v:
                continue
            try:
                x = float(v)
            except ValueError:
                continue
            if x > 0.05:
                el[SYM[int(z)]] = x
        if not 1 <= len(el) <= 4:
            continue
        m = min(el.values())
        out[
            key_from_counts({e: round(v / m * 6) for e, v in el.items()})
        ].append(tg[k])
    return {k: (statistics.median(v), len(v)) for k, v in out.items()}


# ---- reproduction set -------------------------------------------------
REPRO = [
    ("JVASP-1002", "Si", "2.287", ""),
    ("JVASP-8118", "SiC", "2.83--2.99$^a$", ""),
    ("JVASP-39", "AlN", "2.8--3.0$^a$", ""),
    ("JVASP-41", "SiO2", "2.20", ""),
    ("JVASP-1174", "GaAs", "--", ""),
    ("JVASP-1195", "ZnO", "--", ""),
]
rep = []
for jid, f, exp, _ in REPRO:
    d = f"{A}/dft-md/runs/{jid}"
    r0, _n = rho(f"{d}/POSCAR")
    r2, n = rho(f"{d}/relax/CONTCAR")
    v = {}
    for t in ("npt_rt", "npt_anneal"):
        ok = os.path.exists(f"{d}/{t}/relax/wall_time.txt")
        v[t] = "%.3f" % rho(f"{d}/{t}/relax/CONTCAR")[0] if ok else "pending"
    rep.append((f, jid, n, r0, r2, v["npt_rt"], v["npt_anneal"], exp))
# B2O3 NPT runs were done separately; relaxed densities stored as JSON
b = f"{A}/sciglass/runs/B2O3_JVASP-152827"
bp = f"{A}/npt_test/B2O3_npt.json"
bn = json.load(open(bp)) if os.path.exists(bp) else {}
rb0, _ = rho(f"{b}/POSCAR")
rb2, nb = rho(f"{b}/relax/CONTCAR")
rep.append(
    (
        "B2O3",
        "JVASP-152827",
        nb,
        rb0,
        rb2,
        bn.get("npt_rt", "pending"),
        bn.get("npt_anneal", "pending"),
        "1.83",
    )
)

with open(f"{OUT}/tab_repro_dft.tex", "w") as fh:
    for f, jid, n, r0, r2, rt, an, exp in rep:
        fh.write(
            f"{tex_formula(f)} & {jid.split('-')[1]} & {n} & {r0:.3f} & "
            f"{r2:.3f} & {rt} & {an} & {exp} \\\\\n"
        )

# ---- SciGlass set -----------------------------------------------------
TG = sciglass_tg()
sg = []
for d in sorted(glob.glob(f"{A}/sciglass/runs/*/")):
    if not os.path.exists(d + "relax/wall_time.txt"):
        continue
    if not before_cutoff(d + "relax/wall_time.txt"):
        continue
    if MELT_T and melt_t(d) != MELT_T:
        continue
    m = json.load(open(d + "meta.json"))
    r0, n = rho(d + "POSCAR")
    r2, _ = rho(d + "relax/CONTCAR")
    e = float(m["rho_median"])
    steps = nsteps(d + "relax/OSZICAR", "F=")
    tg = TG.get(m["formula"])
    sg.append(
        dict(
            formula=m["formula"],
            jid=m["jid"],
            natoms=n,
            n_meas=int(m["n_meas"]),
            rho_cryst=round(r0, 3),
            rho_dft=round(r2, 3),
            rho_exp=e,
            rho_q1=float(m["rho_q1"]),
            rho_q3=float(m["rho_q3"]),
            err_pct=round((r2 / e - 1) * 100, 1),
            relax_steps=steps,
            tg_K=round(tg[0]) if tg else None,
            tg_n=tg[1] if tg else 0,
        )
    )
sg.sort(key=lambda r: abs(r["err_pct"]))
# Every finished run, then the benchmark set: >= MIN_MEAS density
# measurements and no magnetic transition metal (runs not spin-polarised).
with open(f"{OUT}/sciglass_dft_all.csv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sg[0]))
    w.writeheader()
    w.writerows(sg)
MIN_MEAS = int(os.environ.get("MIN_MEAS", "2"))
MAGNETIC = {"Fe", "Co", "Ni", "Mn", "Cr", "Cu"}
sg_all = sg
sg = [
    r
    for r in sg_all
    if r["n_meas"] >= MIN_MEAS
    and not MAGNETIC & set(re.findall(r"[A-Z][a-z]?", r["formula"]))
]
with open(f"{OUT}/sciglass_dft.csv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sg[0]))
    w.writeheader()
    w.writerows(sg)
with open(f"{OUT}/tab_sciglass.tex", "w") as fh:
    for r in sg:
        dag = (
            "$^\\dagger$"
            if r["relax_steps"] and r["relax_steps"] >= 300
            else ""
        )
        tg = f"{r['tg_K']}" if r["tg_K"] else "--"
        fh.write(
            f"{tex_formula(r['formula'])} & {r['jid'].split('-')[1]} & "
            f"{r['natoms']} & {r['rho_cryst']:.2f} & {r['rho_dft']:.3f}{dag}"
            f" & {r['rho_exp']:.3f} ({r['rho_q1']:.2f}--{r['rho_q3']:.2f}) & "
            f"{r['n_meas']} & {r['err_pct']:+.1f} & {tg} \\\\\n"
        )
ae = [abs(r["err_pct"]) for r in sg]
se = [r["err_pct"] for r in sg]
stats = dict(
    n=len(sg),
    mae_pct=round(statistics.mean(ae), 1),
    median_ae_pct=round(statistics.median(ae), 1),
    mean_signed_pct=round(statistics.mean(se), 1),
    within5=sum(x <= 5 for x in ae),
    within2=sum(x <= 2 for x in ae),
    n_over=sum(x > 0 for x in se),
    n_hit_300=sum(1 for r in sg if (r["relax_steps"] or 0) >= 300),
    r=round(
        statistics.correlation(
            [r["rho_exp"] for r in sg], [r["rho_dft"] for r in sg]
        ),
        3,
    ),
    n_all=len(sg_all),
    mae_all_pct=round(statistics.mean(abs(r["err_pct"]) for r in sg_all), 1),
    median_ae_all_pct=round(
        statistics.median(abs(r["err_pct"]) for r in sg_all), 1
    ),
    n_runs=len(glob.glob(f"{A}/sciglass/runs/*/")),
    n_md_done=sum(
        os.path.exists(d + "/wall_time.txt")
        and before_cutoff(d + "/wall_time.txt")
        for d in glob.glob(f"{A}/sciglass/runs/*")
    ),
)
json.dump(stats, open(f"{OUT}/sciglass_stats.json", "w"), indent=1)
print(json.dumps(stats))
