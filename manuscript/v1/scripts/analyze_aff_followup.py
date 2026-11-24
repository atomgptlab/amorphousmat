"""Results of the ALIGNN-FF follow-up jobs (scripts/jobs/aff_followup.sh and
scripts/jobs/aff_relax_runs.sh).

Reads the extracted results folder (aff/ from ~/amorph_aff_results.tgz):
  relax_more/<id>/              continued relaxations of the published glasses (aff_relax_more.py)
  runs/<id>[_<dims>]_s<seed>/   extra melt-quenches (aff_mq.py)
  relax_runs/<run>/<id>/        continued relaxations of those extra runs (aff_relax_more.py)
and data/aff_sciglass.csv (the published ALIGNN-FF glasses). Reports:
  1. the continued relaxations: convergence, density change, and whether the
     density was still changing (change over the last 500 steps, from density.log)
  2. the paper's ALIGNN-FF density statistics (Fig. 2 and the text), computed
     with plot_parity.py's own functions, for the published densities, with
     the continued densities, and with O9P2Te2 added
  3. seed spread (As2Se3, B2O3) and the As2Se3 cell-size series, with the
     relaxations as run ("capped", 1000 steps) and continued
Writes <out>/aff_sciglass_continued.csv and <out>/aff_followup_stats.json.
Works on partial results (reports how many are done).

    python3 scripts/analyze_aff_followup.py <results dir (aff/)> <out dir>
"""

import csv
import glob
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_parity import family, stats  # noqa: E402  (the paper's own definitions)

DATA = os.path.join(os.path.dirname(HERE), "data")
RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEEDS = {"As2Se3_JVASP-151354": "As2Se3", "B2O3_JVASP-152827": "B2O3"}
MISSING = "O9P2Te2_JVASP-137249"
WINDOW, STILL = 500, 0.2  # steps; |density change| (%) over the window that counts as still changing

pub = {r["id"]: r for r in csv.DictReader(open(os.path.join(DATA, "aff_sciglass.csv")))}
fields = list(next(iter(pub.values())).keys())
dft_formulas = {r["formula"] for r in csv.DictReader(open(os.path.join(DATA, "sciglass_dft.csv")))}
report = {}


def last_window_pct(r):
    """Density change (%) over the last WINDOW steps of a continued relaxation; over the
    whole continuation if it ran fewer steps. Uses density.log (every 50 steps) + the end."""
    pts = [(0, r["rho_start"])]
    f = os.path.join(r["dir"], "density.log")
    if os.path.exists(f):
        pts += [(int(a), float(b)) for a, b, *_ in (ln.split() for ln in open(f) if ln.strip() and ln[0] != "#")]
    base = min(pts, key=lambda p: abs(p[0] - max(r["steps"] - WINDOW, 0)))
    return 100 * (r["rho_end"] / base[1] - 1)


def load_continued(pattern, key):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        r = json.load(open(f))
        r["dir"] = os.path.dirname(f)
        r["last_pct"] = last_window_pct(r)
        r["still_changing"] = (not r["converged"]) and abs(r["last_pct"]) > STILL
        out[key(f, r)] = r
    return out


def summarize_continued(more, expected):
    d = sorted(abs(r["drho_pct"]) for r in more.values())
    unconv = [r for r in more.values() if not r["converged"]]
    return dict(
        done=len(more), expected=expected,
        now_converged=sum(r["converged"] for r in more.values()),
        abs_drho_pct_median=st.median(d) if d else None,
        abs_drho_pct_p90=d[int(0.9 * (len(d) - 1))] if d else None,
        n_abs_drho_over_0p5=sum(x > 0.5 for x in d), n_abs_drho_over_1=sum(x > 1 for x in d),
        still_unconverged=len(unconv),
        still_changing=sum(r["still_changing"] for r in unconv),
        abs_last_pct_median_unconverged=st.median(abs(r["last_pct"]) for r in unconv) if unconv else None,
    )


# 1. continued relaxations of the published glasses
more = load_continued(os.path.join("relax_more", "*", "result.json"), lambda f, r: r["id"])
for k, r in more.items():
    assert abs(r["rho_start"] - float(pub[k]["rho_relaxed"])) < 1e-4, (k, r["rho_start"], pub[k]["rho_relaxed"])
todo = [k for k, r in pub.items() if r["relax_converged"] == "False"]
paper45 = {g["id"] for g in json.load(open(os.path.join(DATA, "struct_dft_aff.json")))["glasses"]}
report["relax_more"] = summarize_continued(more, len(todo))
report["relax_more"].update(
    largest=[dict(id=r["id"], drho_pct=round(r["drho_pct"], 2), steps=r["steps"], converged=r["converged"],
                  fmax_end=round(r["fmax_end"], 3), last_pct=round(r["last_pct"], 2), paper45=r["id"] in paper45)
             for r in sorted(more.values(), key=lambda r: -abs(r["drho_pct"]))[:10]],
    still_changing_ids=[dict(id=r["id"], last_pct=round(r["last_pct"], 2), paper45=r["id"] in paper45)
                        for r in more.values() if r["still_changing"]],
    paper45_done=sum(k in paper45 for k in more),
    paper45_over_0p5=sum(k in paper45 and abs(r["drho_pct"]) > 0.5 for k, r in more.items()),
)

# extra melt-quench runs and their continued relaxations
runs = {}
for f in glob.glob(os.path.join(RES, "runs", "*", "result.json")):
    runs[os.path.basename(os.path.dirname(f))] = json.load(open(f))
rr = load_continued(os.path.join("relax_runs", "*", "*", "result.json"),
                    lambda f, r: os.path.basename(os.path.dirname(os.path.dirname(f))))
for k, r in rr.items():
    assert abs(r["rho_start"] - runs[k]["rho_relaxed"]) < 1e-4, (k, r["rho_start"], runs[k]["rho_relaxed"])
rr_todo = [k for k, r in runs.items() if r.get("status") == "done" and r.get("relax_converged") is False]
report["relax_runs"] = summarize_continued(rr, len(rr_todo))


def run_value(name):
    """(capped, continued) density of an extra run; continued is None while its
    relaxation hit the step limit and has not been continued yet."""
    r = runs.get(name)
    if not r or r.get("status") != "done":
        return None, None
    if name in rr:
        return r["rho_relaxed"], dict(rho=rr[name]["rho_end"], converged=rr[name]["converged"],
                                      still_changing=rr[name]["still_changing"])
    if r["relax_converged"]:
        return r["rho_relaxed"], dict(rho=r["rho_relaxed"], converged=True, still_changing=False)
    return r["rho_relaxed"], None


def pub_value(gid):
    """(capped, continued) density of a published glass (seed 0)."""
    p = pub[gid]
    if gid in more:
        m = more[gid]
        return float(p["rho_relaxed"]), dict(rho=m["rho_end"], converged=m["converged"], still_changing=m["still_changing"])
    if p["relax_converged"] == "True":
        return float(p["rho_relaxed"]), dict(rho=float(p["rho_relaxed"]), converged=True, still_changing=False)
    return float(p["rho_relaxed"]), None


# continued table (+ O9P2Te2 if its run finished)
rows = []
for k, r in pub.items():
    r = dict(r)
    if k in more:
        r["rho_relaxed"] = repr(more[k]["rho_end"])
        r["epot_relaxed"] = repr(more[k]["epot_end"])
        r["relax_steps"] = str(int(r["relax_steps"]) + more[k]["steps"])
        r["relax_converged"] = str(bool(more[k]["converged"]))
    rows.append(r)
mname = f"{MISSING}_s0"
missing = runs.get(mname)
report["O9P2Te2"] = None
if missing and missing.get("status") == "done":
    row = {k: str(missing.get(k, "")) for k in fields}
    cap, cont = run_value(mname)
    if mname in rr:
        row.update(rho_relaxed=repr(rr[mname]["rho_end"]), epot_relaxed=repr(rr[mname]["epot_end"]),
                   relax_steps=str(missing["relax_steps"] + rr[mname]["steps"]),
                   relax_converged=str(bool(rr[mname]["converged"])))
    rows.append(row)
    rexp = missing["rho_exp"]
    report["O9P2Te2"] = dict(rho_exp=rexp, natoms=missing["natoms"], rho_capped=cap,
                             err_capped_pct=round(100 * (cap / rexp - 1), 1), capped_converged=missing["relax_converged"],
                             continued=cont, err_continued_pct=round(100 * (cont["rho"] / rexp - 1), 1) if cont else None)
elif missing:
    report["O9P2Te2"] = dict(status=missing.get("status"), error=missing.get("error", "")[:120])
with open(os.path.join(OUT, "aff_sciglass_continued.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


# 2. the paper's statistics
def pts(table):
    return [dict(exp=float(r["rho_exp"]), calc=float(r["rho_relaxed"]), formula=r["formula"],
                 n=int(r["n_meas"]), err=(float(r["rho_relaxed"]) / float(r["rho_exp"]) - 1) * 100)
            for r in table]


def summary(p):
    s = dict(all=stats(p), n3=stats([x for x in p if x["n"] >= 3]),
             n12=stats([x for x in p if x["n"] < 3]),
             dft_set=stats([x for x in p if x["formula"] in dft_formulas]))
    fams = sorted({family(x["formula"]) for x in p})
    s["family_median_signed_pct"] = {f: st.median([x["err"] for x in p if family(x["formula"]) == f]) for f in fams}
    worst = max(p, key=lambda x: abs(x["err"]))
    s["worst"] = dict(formula=worst["formula"], err_pct=worst["err"])
    return s


variants = {"published": pts(pub.values()), "continued": pts(rows[:len(pub)])}
if len(rows) > len(pub):
    variants["continued_plus_O9P2Te2"] = pts(rows)
report["stats"] = {k: summary(v) for k, v in variants.items()}


# 3. seeds and sizes, as run (capped) and continued
def series(values):
    """values: list of (label, capped, continued). Mean/SD of each set; the continued
    set only counts runs that converged or were continued."""
    cap = [c for _, c, _ in values if c is not None]
    con = [d["rho"] for _, _, d in values if d is not None]
    pend = [lab for lab, c, d in values if c is not None and d is None]
    sd = lambda v: st.stdev(v) if len(v) > 1 else None  # noqa: E731
    return dict(
        capped=dict(n=len(cap), mean=st.mean(cap) if cap else None, sd=sd(cap)),
        continued=dict(n=len(con), mean=st.mean(con) if con else None, sd=sd(con), pending=pend,
                       unconverged=sum(not d["converged"] for _, _, d in values if d),
                       still_changing=sum(d["still_changing"] for _, _, d in values if d)),
        values={lab: dict(capped=None if c is None else round(c, 4), continued=None if d is None else round(d["rho"], 4),
                          converged=None if d is None else d["converged"]) for lab, c, d in values},
    )


seeds = {}
for gid, name in SEEDS.items():
    vals = [("s0", *pub_value(gid))] + [(f"s{s}", *run_value(f"{gid}_s{s}")) for s in range(1, 5)]
    seeds[name] = series(vals)
    seeds[name]["rho_exp"] = float(pub[gid]["rho_exp"])
report["seeds"] = seeds
AS = "As2Se3_JVASP-151354"
size = {int(pub[AS]["natoms"]): [("s0", *pub_value(AS))] + [(f"s{s}", *run_value(f"{AS}_s{s}")) for s in range(1, 5)]}
for k, r in runs.items():
    if re.fullmatch(re.escape(AS) + r"_\d+x\d+x\d+_s\d+", k) and r.get("status") == "done":
        size.setdefault(r["natoms"], []).append((k[len(AS) + 1:], *run_value(k)))
report["as2se3_size"] = {n: series(v) for n, v in sorted(size.items())}
report["runs_done"] = sum(r.get("status") == "done" for r in runs.values())
json.dump(report, open(os.path.join(OUT, "aff_followup_stats.json"), "w"), indent=1)

# printed summary
for key, label in (("relax_more", "continued relaxations (published glasses)"),
                   ("relax_runs", "continued relaxations (extra runs)")):
    m = report[key]
    if not m["done"]:
        print(f"{label}: 0/{m['expected']} done")
        continue
    print(f"{label}: {m['done']}/{m['expected']} done, {m['now_converged']} now converged; "
          f"|drho| median {m['abs_drho_pct_median']:.3f}%, 90th pct {m['abs_drho_pct_p90']:.2f}%; "
          f">0.5%: {m['n_abs_drho_over_0p5']}, >1%: {m['n_abs_drho_over_1']}; still unconverged {m['still_unconverged']}, "
          f"of which density still changing (>{STILL}% over the last {WINDOW} steps) {m['still_changing']}")
m = report["relax_more"]
if m["done"]:
    print(f"   paper-45 glasses done {m['paper45_done']}, >0.5% {m['paper45_over_0p5']}")
    for x in m["largest"][:5]:
        print(f"   {x['id']:30s} {x['drho_pct']:+6.2f}%  steps {x['steps']:4d}  converged {x['converged']}  "
              f"last {WINDOW} steps {x['last_pct']:+.2f}%  paper45 {x['paper45']}")
print("\nALIGNN-FF density statistics (MAE % / median % / mean signed % / within 5 / within 10 / N):")
for name, s in report["stats"].items():
    for sub in ("all", "n3", "n12", "dft_set"):
        t = s[sub]
        print(f"  {name:24s} {sub:8s} {t['mae_pct']:5.2f} / {t['median_ae_pct']:5.2f} / {t['mean_signed_pct']:+5.2f} / "
              f"{t['within5']:3d} / {t['within10']:3d} / {t['n']}")
    fm = s["family_median_signed_pct"]
    print("  " + " " * 24 + "family medians: " + ", ".join(f"{f} {v:+.1f}" for f, v in fm.items())
          + f"; worst {s['worst']['formula']} {s['worst']['err_pct']:+.0f}%")
print(f"\nO9P2Te2: {report['O9P2Te2']}")


def fmt(s):
    out = []
    for kind in ("capped", "continued"):
        t = s[kind]
        if not t["n"]:
            out.append(f"{kind}: none")
            continue
        sd = f"{t['sd']:.3f}" if t["sd"] is not None else "-"
        extra = ""
        if kind == "continued":
            extra = f", {t['unconverged']} unconverged, {t['still_changing']} still changing"
            extra += f", pending {','.join(t['pending'])}" if t["pending"] else ""
        out.append(f"{kind}: mean {t['mean']:.3f} sd {sd} (n {t['n']}{extra})")
    return "; ".join(out)


for name, s in report["seeds"].items():
    vals = " ".join(f"{k}={v['capped']}->{v['continued']}" for k, v in s["values"].items())
    print(f"{name} seeds (exp {s['rho_exp']}): {fmt(s)}\n   {vals}")
print("As2Se3 density by cell size:")
for n, s in report["as2se3_size"].items():
    print(f"   {n:4d} atoms: {fmt(s)}")
print(f"extra melt-quench runs done: {report['runs_done']}/15")
