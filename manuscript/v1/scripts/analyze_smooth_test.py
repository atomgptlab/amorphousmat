"""Results of the three-body-cutoff test (scripts/jobs/aff_smooth_test.sh).

Reads the extracted results folder (smooth/ from ~/amorph_smooth_results.tgz):
  diag/pbe_published.csv         aff_cutoff_diag.py on the 351 published glasses
  relax_hard/<id>/, relax_smooth/<id>/   aff_relax_more.py with AFF-r2SCAN and
                                 with its smooth_messages retrain
  unconverged.list, controls.list
and data/aff_sciglass.csv (which published relaxations converged). Reports:
  1. force diagnostic: share of atoms with a neighbor within 0.002 A of the
     3.5 A three-body cutoff, among all atoms and among the 5% largest-force
     atoms, for converged and unconverged glasses
  2. hard vs smooth relaxations: converged fraction, steps, final fmax and
     density change, for the unconverged glasses and the converged controls,
     and on the glasses done with both models
  3. pile-up of pair distances at 3.5 A and 5.0 A in the final structures
Writes <out>/smooth_test_stats.json. Works on partial results.

    python3 scripts/analyze_smooth_test.py <results dir (smooth/)> <out dir>
"""

import csv
import glob
import json
import os
import re
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
DL, OFFS = 0.002, np.arange(-0.10, 0.1001, 0.01)
pub = {r["id"]: r for r in csv.DictReader(open(os.path.join(DATA, "aff_sciglass.csv")))}
gid = lambda p: re.sub(r"_s\d+$", "", os.path.basename(p.rstrip("/")))  # noqa: E731


def ids(name):
    f = os.path.join(RES, name)
    return [gid(x) for x in open(f).read().split()] if os.path.exists(f) else []


sets = {"unconverged": ids("unconverged.list"), "controls": ids("controls.list")}
report = {}

# 1. force diagnostic on the published structures (paper's model and code)
diag_f = os.path.join(RES, "diag", "pbe_published.csv")
if os.path.exists(diag_f):
    D = list(csv.DictReader(open(diag_f)))
    out = {}
    for label, conv in (("converged", "True"), ("unconverged", "False")):
        g = [r for r in D if pub.get(gid(r["id"]), {}).get("relax_converged") == conv]
        if not g:
            continue
        fa = [float(r["3body_frac_all"]) for r in g]
        ft = [float(r["3body_frac_top"]) for r in g]
        on_max = [float(r["3body_fmax_on"]) >= float(r["3body_fmax_off"]) for r in g]
        out[label] = dict(n=len(g), frac_all_mean=st.mean(fa), frac_top_mean=st.mean(ft),
                          ratio=st.mean(ft) / st.mean(fa) if st.mean(fa) else None,
                          share_glasses_max_force_on_cutoff_atom=sum(on_max) / len(g),
                          fmax_median=st.median(float(r["fmax_atoms"]) for r in g),
                          pair_frac_all_mean=st.mean(float(r["pair_frac_all"]) for r in g),
                          pair_frac_top_mean=st.mean(float(r["pair_frac_top"]) for r in g))
    report["diag"] = out
else:
    report["diag"] = None


# 2. and 3. hard vs smooth relaxations
def pileup(path, rc):
    from ase.io import read
    from ase.neighborlist import neighbor_list
    at = read(path, format="vasp")
    d = neighbor_list("d", at, rc + 0.15)
    cnt = np.array([np.sum(np.abs(d - (rc + o)) < DL) for o in OFFS])
    k = int(np.argmin(np.abs(OFFS)))
    return cnt[k], np.delete(cnt, k).mean()


res = {m: {} for m in ("hard", "smooth")}
for m in res:
    for f in glob.glob(os.path.join(RES, f"relax_{m}", "*", "result.json")):
        r = json.load(open(f))
        r["poscar"] = os.path.join(os.path.dirname(f), "POSCAR_relaxed")
        res[m][r["id"]] = r
relax = {}
for sname, members in sets.items():
    for m in res:
        rs = [res[m][i] for i in members if i in res[m]]
        if not rs:
            continue
        pu = {rc: [pileup(r["poscar"], rc) for r in rs if os.path.exists(r["poscar"])] for rc in (3.5, 5.0)}
        relax[f"{sname}/{m}"] = dict(
            done=len(rs), expected=len(members), converged=sum(r["converged"] for r in rs),
            steps_median=st.median(r["steps"] for r in rs),
            fmax_end_median=st.median(r["fmax_end"] for r in rs),
            abs_drho_pct_median=st.median(abs(r["drho_pct"]) for r in rs),
            pileup_3p5=(sum(a for a, _ in pu[3.5]) / max(sum(b for _, b in pu[3.5]), 1e-9)) if pu[3.5] else None,
            pileup_5p0=(sum(a for a, _ in pu[5.0]) / max(sum(b for _, b in pu[5.0]), 1e-9)) if pu[5.0] else None)
    both = [i for i in members if i in res["hard"] and i in res["smooth"]]
    if both:
        h = [res["hard"][i]["converged"] for i in both]
        s = [res["smooth"][i]["converged"] for i in both]
        relax[f"{sname}/paired"] = dict(
            n=len(both), hard_converged=sum(h), smooth_converged=sum(s),
            smooth_only=sum(b and not a for a, b in zip(h, s)), hard_only=sum(a and not b for a, b in zip(h, s)),
            fmax_end_median_hard=st.median(res["hard"][i]["fmax_end"] for i in both),
            fmax_end_median_smooth=st.median(res["smooth"][i]["fmax_end"] for i in both))
report["relax"] = relax
json.dump(report, open(os.path.join(OUT, "smooth_test_stats.json"), "w"), indent=1, default=float)

if report["diag"]:
    print("force diagnostic (MatPES-PBE, published structures): atoms with a pair within 0.002 A of 3.5 A")
    for k, v in report["diag"].items():
        print(f"  {k:12s} n={v['n']:3d}  of all atoms {v['frac_all_mean']:.3f}  of top-5% force atoms {v['frac_top_mean']:.3f}"
              f"  (x{v['ratio']:.2f}); largest force on such an atom in {100 * v['share_glasses_max_force_on_cutoff_atom']:.0f}% of glasses;"
              f" 5.0 A: {v['pair_frac_all_mean']:.3f} vs {v['pair_frac_top_mean']:.3f}")
else:
    print("force diagnostic: not done yet")
print("\nrelaxations (done/expected, converged, median steps, median final fmax, median |drho| %, pile-up at 3.5 / 5.0 A):")
for k, v in relax.items():
    if k.endswith("paired"):
        print(f"  {k:22s} n={v['n']}: converged hard {v['hard_converged']}, smooth {v['smooth_converged']} "
              f"(smooth only {v['smooth_only']}, hard only {v['hard_only']}); median fmax hard "
              f"{v['fmax_end_median_hard']:.3f}, smooth {v['fmax_end_median_smooth']:.3f}")
    else:
        p35 = f"{v['pileup_3p5']:.2f}" if v["pileup_3p5"] is not None else "-"
        p50 = f"{v['pileup_5p0']:.2f}" if v["pileup_5p0"] is not None else "-"
        print(f"  {k:22s} {v['done']}/{v['expected']}, {v['converged']} converged, steps {v['steps_median']:.0f}, "
              f"fmax {v['fmax_end_median']:.3f}, |drho| {v['abs_drho_pct_median']:.2f}, pile-up {p35} / {p50}")
if not relax:
    print("  none done yet")
