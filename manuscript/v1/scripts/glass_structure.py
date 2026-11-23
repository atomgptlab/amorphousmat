"""Structural metrics of glass models, for comparison with experiment.

Computed directly from the structures (no coarse binning), per glass:
  - density
  - for every element pair A-B: first-peak position of g_AB(r) (r_peak),
    first-shell cutoff at the first minimum of g_AB(r) (r_cut), mean
    distance inside it (r_mean), and the mean number of B neighbors of
    an A atom inside it (cn, the diffraction convention) and inside
    1.25 x the sum of covalent radii (cn_cov)
  - for bonded pairs: distribution of the number of B neighbors around A
    (cn_fraction, e.g. the BO4 fraction N4), total coordination, and
    bond angles B-A-C at each atom (angle_mean, angle_peak)
  - oxide glasses: Qn speciation of Si, P, Ge and the fraction of
    nonbridging oxygen (network formers: Si, P, Ge, B, Al)
  - non-oxide glasses: fraction of homopolar bonds
  - boron glasses: fraction of B in three-membered B3O3 / B3S3 rings
    (boroxol rings and their sulfide analog)

Bonded pairs: in glasses with O, N or F, cation-anion pairs only (anions:
N O F S Se Cl Br I; Te counts as a cation when one of these is present).
Otherwise (chalcogenides, elements, SiC, GaAs) every pair whose first
peak lies within 1.15 x the covalent-radius sum, homopolar bonds included.

Output: one row per value (long format), with columns
id, glass, setting, source, natoms, quantity, center, neighbor, value, definition.
`glass` is the reduced formula with elements in alphabetical order (as in
data/sciglass_dft.csv), so rows join on it with the experimental table.

    python3 glass_structure.py [--ranges ranges.csv] <out.csv> <label> '<glob>' ...

A pattern starting with @ is a file listing one structure path per line.

--ranges takes the file written by `compare_exp.py --ranges`: coordination
numbers are then also counted inside the integration ranges that the
experimental papers state (quantity cn_range), for like-for-like comparison.

e.g. locally
    python3 scripts/glass_structure.py struct.csv \\
        dft 'data/structures/dft_sciglass/*.vasp' \\
        dft 'data/structures/dft_reproduction/*.vasp'
and on the machine with the runs (in AMORPH_ROOT)
    python3 glass_structure.py struct.csv dft 'sciglass/runs/*/relax/CONTCAR' \\
        aff 'alignn_ff_sciglass/matpes_pbe/*_s0/POSCAR_relaxed'
"""

import csv
import glob
import itertools
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from ase.data import covalent_radii
from ase.formula import Formula
from ase.io import read
from ase.neighborlist import neighbor_list
from scipy.ndimage import gaussian_filter1d

RMAX, DR = 6.0, 0.01
EDGES = np.arange(0, RMAX + DR / 2, DR)
R = 0.5 * (EDGES[1:] + EDGES[:-1])
ANIONS = {"N", "O", "F", "S", "Se", "Cl", "Br", "I"}
IONIC = {"O", "N", "F"}
FORMERS = {"Si", "P", "Ge", "B", "Al"}
# non-oxide glasses: a pair is bonded if its first g(r) peak lies within
# BOND_FACTOR x the covalent-radius sum (1.15 keeps As-Se, As-As, Ga-As,
# Si-C and Te-Te bonds but not the 2.9 A Se...Se contacts in As2Se3)
BOND_FACTOR = 1.15
QN_CENTERS = ("Si", "P", "Ge")
SETTINGS = ("twostep", "npt_rt", "npt_anneal")


def glass_key(at):
    """Reduced formula, elements alphabetical, e.g. 'AlLiO4Si', 'O2Si'."""
    c = Formula(at.get_chemical_formula()).reduce()[0].count()
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(c.items()))


def id_from_path(path):
    """('As2Se3_JVASP-151354', 'twostep') from the various run layouts."""
    base = os.path.basename(path)
    if base in ("CONTCAR", "POSCAR", "POSCAR_relaxed", "POSCAR_quench"):
        parts = [p for p in os.path.dirname(path).split(os.sep) if p]
        name = parts[-2] if parts[-1] == "relax" else parts[-1]
        return re.sub(r"_s\d+$", "", name), ""
    stem = re.sub(r"\.(vasp|poscar)$", "", base)
    for s in SETTINGS:
        if stem.endswith("_" + s):
            return stem[: -len(s) - 1], s
    return stem, ""


def first_shell(d):
    """g(r)-based first peak and first minimum for one pair's distances."""
    h, _ = np.histogram(d, EDGES)
    if h.sum() < 5:
        return None
    shell = 4 * np.pi * R**2 * DR
    g = h / shell
    gp = gaussian_filter1d(g, 3)  # sigma 0.03 A, for the peak position
    gm = gaussian_filter1d(g, 6)  # sigma 0.06 A, for the minimum
    i0 = int(np.searchsorted(R, d.min()))
    win = gp[i0 : i0 + int(0.8 / DR)]
    # first local maximum that reaches 30% of the window maximum
    loc = [
        k for k in range(1, len(win) - 1)
        if win[k] >= win[k - 1] and win[k] > win[k + 1] and win[k] >= 0.3 * win.max()
    ]
    ip = i0 + (loc[0] if loc else int(np.argmax(win)))
    rp = R[ip]
    if 0 < ip < len(R) - 1:
        y0, y1, y2 = gp[ip - 1 : ip + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            rp += 0.5 * DR * (y0 - y2) / den
    k = int(np.argmax(gm[ip : ip + int(0.5 / DR)])) + ip  # top of smoothed peak
    top = gm[k]
    while k < len(R) - 2 and gm[k] > 0.01 * top and gm[k + 1] < gm[k]:
        k += 1
    # main peak (for nonbonded pairs) and the peak beyond the first shell
    r_main = R[i0 + int(np.argmax(gp[i0 : i0 + int(1.2 / DR)]))]
    after = gm[k : k + int(1.5 / DR)]
    r_after = R[k + int(np.argmax(after))] if after.size and after.max() > 0 else np.nan
    return rp, R[k] + 0.5 * DR, r_main, r_after


def analyse(at, extra=None):
    """extra: {(A, B): [(A, B, rmin, rmax), ...], "all": [(A, rmin, rmax)]}
    explicit integration ranges (from the experimental definitions)."""
    extra = extra or {}
    sym = np.array(at.get_chemical_symbols())
    n = len(at)
    els = sorted(set(sym))
    cnt = Counter(sym)
    ionic = bool(IONIC & set(els))
    anions = (ANIONS & set(els)) if ionic else set()
    i, j, d, D = neighbor_list("ijdD", at, RMAX)
    rows = []  # (quantity, center, neighbor, value, definition)
    rho = at.get_masses().sum() * 1.66053906660 / at.get_volume()
    rows.append(("density", "", "", rho, "g/cm3"))

    cut = {}  # (a, b) -> bonding cutoff, for bonded pairs
    for a, b in itertools.combinations_with_replacement(els, 2):
        m = (sym[i] == a) & (sym[j] == b)
        fs = first_shell(d[m])
        if fs is None:
            continue
        rp, rc, r_main, r_after = fs
        rcov = 1.25 * (
            covalent_radii[at[np.where(sym == a)[0][0]].number]
            + covalent_radii[at[np.where(sym == b)[0][0]].number]
        )
        if ionic:
            bonded = (a in anions) != (b in anions)
        else:
            bonded = rp <= rcov / 1.25 * BOND_FACTOR
        inside = d[m] < rc
        tag = "bonded" if bonded else "nonbonded"
        rows += [
            ("r_peak", a, b, rp, tag),
            ("r_cut", a, b, rc, tag),
            ("r_mean", a, b, d[m][inside].mean(), tag),
            # second-neighbor peak: beyond the bond shell for bonded pairs,
            # the main g(r) peak for nonbonded pairs (e.g. Si...Si, O...O)
            ("r_peak2", a, b, r_after if bonded else r_main, tag),
        ]
        for c, e, lo, hi in extra.get((a, b), []) + (
            extra.get((b, a), []) if a != b else []
        ):
            sel = (sym[i] == c) & (sym[j] == e) & (d >= lo) & (d < hi)
            rows.append(("cn_range", c, e, sel.sum() / cnt[c], f"{lo:g}-{hi:g} A"))
        for c, e in ((a, b), (b, a)) if a != b else ((a, b),):
            rows.append(("cn", c, e, inside.sum() / cnt[c], f"r < {rc:.2f} A; {tag}"))
            rows.append(
                ("cn_cov", c, e, (d[m] < rcov).sum() / cnt[c], f"r < {rcov:.2f} A")
            )
        if bonded:
            cut[(a, b)] = cut[(b, a)] = rc

    # bonds and per-atom neighbor counts
    bond = np.array([cut.get((p, q), 0.0) for p, q in zip(sym[i], sym[j])]) > d
    ib, jb, Db = i[bond], j[bond], D[bond]
    for (a, b), _ in sorted(cut.items()):
        per = np.bincount(ib[sym[jb] == b], minlength=n)[sym == a]
        for k, c in sorted(Counter(per).items()):
            rows.append(("cn_fraction", a, b, c / len(per), f"CN={k}"))
    tot = np.bincount(ib, minlength=n)
    for a in els:
        if any(p == a for p, _ in cut):
            rows.append(("cn", a, "all", tot[sym == a].mean(), "bonded pairs"))
            for k, c in sorted(Counter(tot[sym == a]).items()):
                rows.append(("cn_fraction", a, "all", c / cnt[a], f"CN={k}"))
    rows.append(("cn", "all", "all", tot.mean(), "bonded pairs"))
    # total CN within explicit ranges (any neighbor species)
    for c, lo, hi in extra.get("all", []):
        if c in cnt:
            sel = (sym[i] == c) & (d >= lo) & (d < hi)
            rows.append(("cn_range", c, "all", sel.sum() / cnt[c], f"{lo:g}-{hi:g} A"))

    # bond angles b-a-c at each atom
    ang = {}
    for c in range(n):
        sel = ib == c
        if sel.sum() < 2:
            continue
        u = Db[sel] / np.linalg.norm(Db[sel], axis=1)[:, None]
        nb = sym[jb[sel]]
        for p, q in itertools.combinations(range(len(u)), 2):
            t = np.degrees(np.arccos(np.clip(u[p] @ u[q], -1, 1)))
            key = (sym[c], "-".join(sorted((nb[p], nb[q]))))
            ang.setdefault(key, []).append(t)
    for (c, pair), v in sorted(ang.items()):
        if len(v) < 10:
            continue
        h, e = np.histogram(v, np.arange(0, 181, 1.0))
        pk = 0.5 * (e[:-1] + e[1:])[np.argmax(gaussian_filter1d(h * 1.0, 3))]
        rows.append(("angle_mean", c, pair, float(np.mean(v)), f"n={len(v)}"))
        rows.append(("angle_peak", c, pair, float(pk), f"n={len(v)}"))
        rows.append(("angle_std", c, pair, float(np.std(v)), f"n={len(v)}"))

    # oxide network: Qn and nonbridging oxygen
    if "O" in els and FORMERS & set(els):
        nf = np.isin(sym[jb], list(FORMERS))
        nf_per_o = np.bincount(ib[nf], minlength=n)  # formers bonded to each atom
        is_o = sym == "O"
        bridging = is_o & (nf_per_o >= 2)
        f1 = (is_o & (nf_per_o == 1)).sum() / is_o.sum()
        f0 = (is_o & (nf_per_o == 0)).sum() / is_o.sum()
        rows.append(("nbo_fraction", "O", "", f1, "O bonded to one former"))
        rows.append(("other", "O", "", f0, "free O fraction (no former)"))
        for x in QN_CENTERS:
            idx = np.where(sym == x)[0]
            if len(idx) == 0:
                continue
            q = [
                int(bridging[jb[(ib == c) & is_o[jb]]].sum()) for c in idx
            ]
            for k, c in sorted(Counter(q).items()):
                rows.append(("qn_fraction", x, f"Q{k}", c / len(q), ""))

    # boroxol-type rings: fraction of B in B3X3 three-membered rings (X = O, S)
    if "B" in els:
        for x in ("O", "S"):
            if x not in els:
                continue
            link = defaultdict(set)  # (b1, b2) -> bridging X atoms
            for xi in np.where(sym == x)[0]:
                bs = sorted(jb[(ib == xi) & (sym[jb] == "B")])
                for b1, b2 in itertools.combinations(bs, 2):
                    link[(b1, b2)].add(xi)
            nbr = defaultdict(set)
            for b1, b2 in link:
                nbr[b1].add(b2)
                nbr[b2].add(b1)
            ring = set()
            for b1, b2 in link:
                for b3 in nbr[b1] & nbr[b2]:
                    if b3 <= b2:
                        continue
                    e12, e13, e23 = link[(b1, b2)], link[tuple(sorted((b1, b3)))], link[(b2, b3)]
                    if any(len({p, q, r}) == 3 for p in e12 for q in e13 for r in e23):
                        ring |= {b1, b2, b3}
            rows.append(("ring_fraction", "B", f"B3{x}3",
                         len(ring) / cnt["B"], f"fraction of B in B3{x}3 rings"))

    # chalcogenides etc.: homopolar bond fraction
    if not ionic and len(els) > 1:
        half = ib < jb
        pairs = Counter(
            "-".join(sorted((p, q))) for p, q in zip(sym[ib[half]], sym[jb[half]])
        )
        nb = sum(pairs.values())
        for p, c in sorted(pairs.items()):
            a, b = p.split("-")
            if a == b:
                rows.append(("homopolar_fraction", a, p, c / nb, "of all bonds"))
        homo = sum(c for p, c in pairs.items() if len(set(p.split("-"))) == 1)
        rows.append(("homopolar_fraction", "all", "all", homo / nb, "of all bonds"))
    return rows


def read_ranges(path):
    """Ranges file from compare_exp.py --ranges: glass,center,neighbor,rmin,rmax."""
    out = {}
    if not path:
        return out
    for r in csv.DictReader(open(path)):
        g, c, e = r["glass"], r["center"], r["neighbor"]
        lo, hi = float(r["rmin"]), float(r["rmax"])
        d = out.setdefault(g, {})
        if e == "all":
            d.setdefault("all", []).append((c, lo, hi))
        else:
            d.setdefault(tuple(sorted((c, e))), []).append((c, e, lo, hi))
    return out


def main():
    args = sys.argv[1:]
    ranges = {}
    if "--ranges" in args:
        k = args.index("--ranges")
        ranges = read_ranges(args[k + 1])
        del args[k : k + 2]
    if len(args) < 3 or len(args) % 2 == 0:
        sys.exit(__doc__)
    out, specs = args[0], args[1:]
    cols = "id glass setting source natoms quantity center neighbor value definition"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols.split())
        for label, pattern in zip(specs[::2], specs[1::2]):
            if pattern.startswith("@"):  # file with one structure path per line
                files = [ln.strip() for ln in open(pattern[1:]) if ln.strip()]
            else:
                files = sorted(glob.glob(pattern))
            print(f"{label}: {len(files)} structures from {pattern}", flush=True)
            for f in files:
                at = read(f, format="vasp")
                gid, setting = id_from_path(f)
                for q, c, e, v, defn in analyse(at, ranges.get(glass_key(at))):
                    w.writerow(
                        [gid, glass_key(at), setting, label, len(at), q, c, e,
                         f"{v:.4f}", defn]
                    )


if __name__ == "__main__":
    main()
