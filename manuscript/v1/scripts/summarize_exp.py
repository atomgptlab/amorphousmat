"""Headline numbers of the structure-vs-experiment comparison.

Joins compare_exp.py output with the experimental table (for the `checked`
column) and reports each finding twice: with every unflagged value ("all"),
and with only values verified against the full text and carrying no flag
("verified"). DFT is restricted to the paper's glasses (struct_dft_aff.json);
"same glasses" rows use only glasses that have both a DFT and an ALIGNN-FF value.

    python3 summarize_exp.py <structure_vs_exp.csv> <exp_structure.csv> <struct_dft_aff.json>
"""
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict

CMP, EXP, PAPER = sys.argv[1:4]
paper = {re.sub(r"_JVASP.*", "", g["id"]) for g in json.load(open(PAPER))["glasses"]}
from ase.formula import Formula  # noqa: E402


def red(f):  # the same key as compare_exp.py: reduced formula, elements alphabetical
    f = f.strip()
    try:
        c = Formula(f).reduce()[0].count()
    except Exception:
        return f
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(c.items()))


paper_red = {red(f) for f in paper}
exp = list(csv.DictReader(open(EXP)))
K = ("glass", "quantity", "center", "neighbor", "definition", "reference")
def num(v):  # compare_exp.py rewrites values as floats (2.40 -> 2.4), so match numerically
    try:
        return round(float(v), 6)
    except ValueError:
        return v


checked = {}
for r in exp:
    k = tuple(r[k] for k in K) + (num(r["value"]),)
    assert k not in checked, k
    checked[k] = r["checked"]


def is_verified(r):
    k = tuple(r[k] for k in K) + (num(r["exp"]),)
    assert k in checked, k
    c = checked[k]
    return "verified" in c and "abstract" not in c and not r["flags"].strip()


rows = []
for r in csv.DictReader(open(CMP)):
    if r["sim"] in ("", None) or r["flags"].strip():
        continue
    if r["source"] == "dft" and red(r["glass"]) not in paper_red:
        continue
    r["verified"] = is_verified(r)
    r["pct"] = 100 * float(r["diff"]) / float(r["exp"]) if float(r["exp"]) else float("nan")
    rows.append(r)


def els(g):
    return set(re.findall(r"[A-Z][a-z]?", g))


def fam(g):
    e = els(g)
    return "oxide" if "O" in e else ("non-oxide")


def paired(rs, val):
    """Values keyed by the experimental row, kept only where both DFT and ALIGNN-FF exist."""
    d = defaultdict(dict)
    for r in rs:
        d[tuple(r[k] for k in K) + (num(r["exp"]),)][r["source"]] = (val(r), r["glass"])
    return [v for v in d.values() if "dft" in v and "aff" in v]


def report(title, sel, val=lambda r: r["pct"], unit="%", signed=True):
    print(f"\n== {title}")
    for subset in ("all", "verified"):
        pr = paired([r for r in sel if subset == "all" or r["verified"]], val)
        if not pr:
            print(f"  {subset:8s} no paired values"); continue
        g = {v["dft"][1] for v in pr}
        fmt = "{:+.2f}" if signed else "{:.2f}"
        print(f"  {subset:8s} DFT " + fmt.format(st.mean(v["dft"][0] for v in pr)) + unit
              + "  ALIGNN-FF " + fmt.format(st.mean(v["aff"][0] for v in pr)) + unit
              + f"  (same {len(pr)} values, {len(g)} glasses)")


bl = [r for r in rows if r["quantity"] == "bond_length"]
for f in ("oxide", "non-oxide"):
    report(f"bond lengths, {f} glasses (sim - exp, % of exp)", [r for r in bl if fam(r["glass"]) == f])


def show(title, cond):
    print(f"\n== {title}")
    for r in sorted((r for r in rows if cond(r)), key=lambda r: (r["glass"], r["center"], r["neighbor"], r["definition"], r["source"])):
        print(f"  {r['glass']:10s} {r['quantity']:12s} {r['center']}-{r['neighbor']:6s} {r['source']:3s} "
              f"sim {float(r['sim']):6.3f}  exp {float(r['exp']):6.3f}  [{'verified' if r['verified'] else 'unverified'}] "
              f"{r['match']:14s} {r['definition'][:55]}")


show("As2Se3 coordination", lambda r: r["glass"] == "As2Se3" and r["quantity"] == "cn")
show("TeO2 Te-O coordination (same integration ranges)", lambda r: r["glass"] == "O2Te" and r["quantity"] == "cn")
show("Qn in Na2Si2O5 and metaphosphates", lambda r: r["quantity"] == "qn_fraction" and (r["glass"] in ("Na2O5Si2",) or "P" in els(r["glass"])) and r["center"] in ("Si", "P"))
report("coordination numbers, mean |sim - exp|", [r for r in rows if r["quantity"] == "cn"],
       val=lambda r: abs(float(r["diff"])), unit="", signed=False)
print("\n== paper glasses with experimental values (DFT side)")
for subset in ("all", "verified"):
    g = {r["glass"] for r in rows if r["source"] == "dft" and (subset == "all" or r["verified"])}
    print(f"  {subset:8s} {len(g)} glasses")
