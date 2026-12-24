"""Compare each universal force field's melt-quench glass density with
SciGlass (and DFT, ALIGNN-FF) on the 110 benchmark glasses.
usage: python collect.py [runs_dir]  -> uff_results.csv, uff_summary.csv
"""

import csv
import glob
import json
import os
import statistics as st
import sys

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
ref = {r["jid"]: r for r in csv.DictReader(open("bench110_dft.csv"))}
aff, aff_t = {}, []
p = "../alignn_ff_sciglass/matpes_pbe"
for f in glob.glob(f"{p}/*/result.json"):
    d = json.load(open(f))
    if d.get("status") == "done" and d.get("jid") in ref:
        aff[d["jid"]] = d["rho_relaxed"]
        if d.get("wall_s"):
            aff_t.append(d["wall_s"])  # earlier run on cluster GPUs

rows, res = [], {}
for f in sorted(glob.glob(f"{RUNS}/*/*/result.json")):
    try:
        d = json.load(open(f))
    except ValueError:  # truncated (e.g. power loss); rerun on the Spark
        continue
    j = d.get("jid")
    # model = run folder name, so set-aside runs (e.g. *_GPa_stress) and
    # non-model folders are kept apart from the live model results
    d["model"] = f.split(os.sep)[-3]
    if j not in ref or d["model"].startswith("."):
        continue
    r = ref[j]
    e = float(r["rho_exp"])
    rho = d.get("rho_relaxed")
    rows.append(
        dict(
            model=d["model"],
            formula=r["formula"],
            jid=j,
            natoms=d.get("natoms"),
            status=d.get("status"),
            rho_exp=e,
            rho_dft=float(r["rho_dft"]),
            rho_model=round(rho, 4) if rho else "",
            err_pct=round((rho / e - 1) * 100, 2) if rho else "",
            relax_converged=d.get("relax_converged"),
            relax_steps=d.get("relax_steps"),
            wall_s=round(d.get("wall_s", 0)),
            host=d.get("host"),
        )
    )
    if rho:
        res.setdefault(d["model"], {})[j] = rho
res["alignn-ff-matpes-pbe"] = aff
res["dft-pbe"] = {j: float(r["rho_dft"]) for j, r in ref.items()}
res["parent-crystal"] = {j: float(r["rho_cryst"]) for j, r in ref.items()}

with open("uff_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"])
    w.writeheader()
    w.writerows(rows)

T = {}
for x in rows:
    if x["rho_model"] and x["wall_s"]:
        T.setdefault(x["model"], []).append(x["wall_s"])

if aff_t:
    T["alignn-ff-matpes-pbe"] = aff_t


def stats(m, P):
    js = sorted(P)
    p = [P[j] for j in js]
    e = [float(ref[j]["rho_exp"]) for j in js]
    err = [(a / b - 1) * 100 for a, b in zip(p, e)]
    ab = [abs(x) for x in err]
    n = len(js)
    mp, me = sum(p) / n, sum(e) / n
    r = (
        sum((a - mp) * (b - me) for a, b in zip(p, e))
        / (sum((a - mp) ** 2 for a in p) * sum((b - me) ** 2 for b in e))
        ** 0.5
    )
    nfail = sum(1 for x in rows if x["model"] == m and not x["rho_model"])
    return dict(
        model=m,
        n_done=n,
        n_failed=nfail,
        mae_gcc=round(sum(abs(a - b) for a, b in zip(p, e)) / n, 3),
        mae_pct=round(sum(ab) / n, 2),
        median_ae_pct=round(st.median(ab), 2),
        mean_signed_pct=round(sum(err) / n, 2),
        within5=sum(x <= 5 for x in ab),
        within10=sum(x <= 10 for x in ab),
        r=round(r, 3),
        # timing (Spark runs only): per-glass wall time with several
        # glasses sharing one GPU, so per-glass times are inflated
        total_task_h=round(sum(T[m]) / 3600, 1) if m in T else "",
        median_task_min=round(st.median(T[m]) / 60, 1) if m in T else "",
    )


S = sorted(
    (stats(m, P) for m, P in res.items() if len(P) > 1),
    key=lambda s: s["mae_pct"],
)
with open("uff_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(S[0]))
    w.writeheader()
    w.writerows(S)
for s in S:
    print(
        f"{s['model']:24s} n={s['n_done']:3d} fail={s['n_failed']:2d} "
        f"MAE={s['mae_gcc']:.3f} g/cc {s['mae_pct']:5.2f}% "
        f"med={s['median_ae_pct']:5.2f}% "
        f"signed={s['mean_signed_pct']:+6.2f}% w5={s['within5']:3d} r={s['r']}"
    )
