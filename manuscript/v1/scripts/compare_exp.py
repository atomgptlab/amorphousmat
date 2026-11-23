"""Join simulated structural metrics with the experimental reference table.

Inputs: the long-format output of glass_structure.py and one or more
experimental CSVs with columns
glass,composition_reported,quantity,center,neighbor,value,uncertainty,unit,
method,temperature,definition,reference,doi,evidence,access

Matching (experimental quantity -> simulated quantity, `match` column):
  bond_length   -> r_peak if the definition calls it a peak position (and
                   not a fit), else r_mean (mean distance in the first shell)
  distance_2nd  -> r_peak2 (second-neighbor peak)
  cn            -> cn_range when the definition states an integration range
                   ("closer than 2.80 A", "between 2.1 and 3.0 A",
                   "1.50-2.36 A", "cutoff 2.95 A", per-pair "2.90 (As-As)");
                   otherwise cn (first-minimum cutoff)
  cn_fraction   -> cn_fraction at the CN named in the definition ("CN=4",
                   "N4", "Al(IV)", "TeO4", "threefold"); oxide glasses
                   default to O neighbors
  qn_fraction, nbo_fraction, homopolar_fraction, ring_fraction, density
                -> same name
  angle         -> angle_std if the definition is a spread/deviation/width,
                   else angle_mean
Glasses are matched on the reduced formula with alphabetical elements.

Two steps, because counting inside the experimental ranges needs the
structures:
    python3 compare_exp.py --ranges ranges.csv <exp.csv> ...
    python3 glass_structure.py --ranges ranges.csv struct.csv <label> '<glob>' ...
    python3 compare_exp.py <struct.csv> <out.csv> <exp.csv> ...
"""

import csv
import re
import sys
from collections import defaultdict

from ase.formula import Formula

ROMAN = {"VI": 6, "IV": 4, "V": 5, "III": 3, "II": 2}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
NUM = r"(\d+(?:\.\d+)?)"
UNIT = r"\s*(?:A\b|Å|angstrom)"


def key(f):
    f = f.strip()
    try:
        c = Formula(f).reduce()[0].count()
    except Exception:
        return f
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(c.items()))


def cn_from_definition(center, defn):
    """Coordination number named in a cn_fraction definition, or None."""
    d = defn or ""
    for pat in (r"CN\s*=\s*(\d)", r"\bN(\d)\b", rf"{center}[A-Z][a-z]?(\d)"):
        m = re.search(pat, d)
        if m:
            return int(m.group(1))
    m = re.search(rf"{center}\s*\(?\[?(VI|IV|V|III|II)\]?\)?", d)
    if m:
        return ROMAN[m.group(1)]
    m = re.search(r"\b(one|two|three|four|five|six)-?fold", d, re.I)
    if m:
        return WORDS[m.group(1).lower()]
    return None


def ranges_from_definition(center, neighbor, defn):
    """Integration ranges stated in a cn definition.

    Returns a list of (center, neighbor, rmin, rmax); for neighbor 'all'
    with per-pair cutoffs, one entry per pair (summed later)."""
    d = (defn or "").replace("–", "-").replace("—", "-")
    per_pair = re.findall(NUM + r"\s*(?:A|Å)?\s*\((\w+)-(\w+)\)", d)
    if per_pair:
        out = []
        for r, a, b in per_pair:
            if neighbor == "all" and center in (a, b):
                out.append((center, b if a == center else a, 0.0, float(r)))
            elif {a, b} == {center, neighbor}:
                out.append((center, neighbor, 0.0, float(r)))
        return out
    for pat in (r"between\s+" + NUM + r"\s+and\s+" + NUM + UNIT,
                NUM + r"\s*-\s*" + NUM + UNIT):
        m = re.search(pat, d)
        if m:
            return [(center, neighbor, float(m.group(1)), float(m.group(2)))]
    for pat in (r"(?:closer than|cutoff(?: of)?|up to|r\s*<|<)\s*~?" + NUM + UNIT,):
        m = re.search(pat, d)
        if m:
            return [(center, neighbor, 0.0, float(m.group(1)))]
    return []


def read_exp(paths):
    for path in paths:
        for e in csv.DictReader(open(path)):
            try:
                e["x"] = float(e["value"])
            except ValueError:
                continue
            e["g"] = key(e["glass"])
            yield e


def write_ranges(out, paths):
    seen = set()
    for e in read_exp(paths):
        if e["quantity"] != "cn":
            continue
        for c, n, lo, hi in ranges_from_definition(e["center"], e["neighbor"], e["definition"]):
            seen.add((e["g"], c, n, lo, hi))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["glass", "center", "neighbor", "rmin", "rmax"])
        w.writerows(sorted(seen))
    print(len(seen), "integration ranges ->", out)


SUBSHELL = re.compile(
    r"\b(non-?bridging|bridging|short|long|subshell|sub-shell|first \(short\)|"
    r"second \(long\)|p[-–]o(b|nb)|ca[-–]onb)\b", re.I)


def lookup(vals, e):
    """(sim value, alternative, match label) for one experimental row."""
    q, c, n, defn = e["quantity"], e["center"], e["neighbor"], e["definition"] or ""
    dl = defn.lower()
    pair = tuple(sorted((c, n)))
    # one part of a split first shell (bridging/nonbridging, short/long) is not
    # comparable to a whole-shell value unless the paper gives its range
    if q in ("bond_length", "cn") and SUBSHELL.search(defn) and not (
        q == "cn" and ranges_from_definition(c, n, defn)
    ):
        return None, None, ""
    if q == "bond_length":
        peak = "peak" in dl and not re.search(r"fit|gaussian|mean", dl)
        a, b = ("r_peak", "r_mean") if peak else ("r_mean", "r_peak")
        return vals.get((a, *pair)), vals.get((b, *pair)), a
    if q == "distance_2nd":
        return vals.get(("r_peak2", *pair)), vals.get(("r_peak", *pair)), "r_peak2"
    if q == "cn":
        rng = ranges_from_definition(c, n, defn)
        if rng:
            v = [vals.get(("cn_range", rc, rn, f"{lo:g}-{hi:g} A")) for rc, rn, lo, hi in rng]
            if None not in v:
                label = ", ".join(f"{rc}-{rn} {lo:g}-{hi:g} A" for rc, rn, lo, hi in rng)
                return sum(v), vals.get(("cn", c, n)), f"cn_range {label}"
        return vals.get(("cn", c, n)), vals.get(("cn_cov", c, n)), "cn"
    if q == "cn_fraction":
        k = cn_from_definition(c, defn)
        nb = n or ("O" if re.search(r"O(?![a-z])", e["g"]) else "")
        if k is None or not any(t[:3] == ("cn_fraction", c, nb) for t in vals if len(t) == 4):
            return None, None, ""
        return vals.get(("cn_fraction", c, nb, f"CN={k}"), 0.0), None, f"cn_fraction CN={k}"
    if q == "qn_fraction":
        if not any(t[:2] == ("qn_fraction", c) for t in vals):
            return None, None, ""
        return vals.get(("qn_fraction", c, n), 0.0), None, "qn_fraction"
    if q == "nbo_fraction":
        return vals.get(("nbo_fraction", "O", "")), None, "nbo_fraction"
    if q == "ring_fraction":
        hit = [v for t, v in vals.items() if t[0] == "ring_fraction" and t[1] == c]
        return (hit[0] if hit else None), None, "ring_fraction"
    if q == "angle":
        outer = "-".join(sorted(n.split("-")))
        if re.search(r"spread|deviation|width|rms", " ".join(dl.split()[:3])):
            return vals.get(("angle_std", c, outer)), None, "angle_std"
        return vals.get(("angle_mean", c, outer)), vals.get(("angle_peak", c, outer)), "angle_mean"
    if q == "homopolar_fraction":
        nn = n if n == "all" else "-".join(sorted(n.split("-")))
        cc = "all" if nn == "all" else nn.split("-")[0]
        return vals.get(("homopolar_fraction", cc, nn)), None, "homopolar_fraction"
    if q == "density":
        return vals.get(("density", "", "")), None, "density"
    return None, None, ""


def main():
    args = sys.argv[1:]
    if args and args[0] == "--ranges":
        return write_ranges(args[1], args[2:])
    if len(args) < 3:
        sys.exit(__doc__)
    struct, out, exps = args[0], args[1], args[2:]
    sim = defaultdict(dict)  # (glass, source, setting) -> {key: value}
    for r in csv.DictReader(open(struct)):
        run = (r["glass"], r["source"], r["setting"])
        k = (r["quantity"], r["center"], r["neighbor"])
        if r["quantity"] in ("cn_fraction", "cn_range"):
            k = k + (r["definition"],)
        sim[run][k] = float(r["value"])
    cols = [
        "glass", "quantity", "center", "neighbor", "definition", "exp", "exp_unc",
        "method", "reference", "doi", "access", "composition_reported", "flags",
        "source", "setting", "match", "sim", "sim_alt", "diff",
    ]
    n_rows = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for e in read_exp(exps):
            for run in sorted(sim):
                if run[0] != e["g"]:
                    continue
                v, alt, match = lookup(sim[run], e)
                if v is None:
                    continue
                w.writerow([
                    e["g"], e["quantity"], e["center"], e["neighbor"], e["definition"],
                    e["x"], e["uncertainty"], e["method"], e["reference"], e["doi"],
                    e["access"], e["composition_reported"], e.get("flags", ""),
                    run[1], run[2], match,
                    f"{v:.4f}", "" if alt is None else f"{alt:.4f}", f"{v - e['x']:+.4f}",
                ])
                n_rows += 1
    print(n_rows, "matched rows ->", out)


if __name__ == "__main__":
    main()
