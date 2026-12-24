"""How glass-like are generated structures? Order metrics on the test set.

For the reference ALIGNN-FF glasses, ALIGNN-Inverse and the three language
models (AtomGPT-Inverse, AtomGPT-Inverse-X Qwen and Mistral), per glass:
  grid    fraction of fractional coordinates within 0.005 of a multiple
          of 1/24 (0.24 for continuous random coordinates)
  cos_x   RDF cosine with the parent crystal supercell from the
          AtomGPT-Inverse-X prompt (same rdf() as eval_amorph.py / eval_csp.py)
  cos_ref RDF cosine with the reference glass
Only parsed outputs with the correct composition are scored for the LLMs.

    python llm_order_metrics.py <amorphgpt dir> <csp_eval_test.json> out.json
"""

import json
import re
import sys
from collections import Counter

import numpy as np


def cell(a, b, c, al, be, ga):
    al, be, ga = np.radians([al, be, ga])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.array(
        [
            [a, 0, 0],
            [b * np.cos(ga), b * np.sin(ga), 0],
            [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 1e-9))],
        ]
    )


def parse(text):
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    lat = cell(
        *[float(x) for x in lines[0].split()[:3]],
        *[float(x) for x in lines[1].split()[:3]],
    )
    els, xyz = [], []
    for ln in lines[2:]:
        p = ln.split()
        if len(p) >= 4 and re.match(r"^[A-Z][a-z]?$", p[0]):
            try:
                xyz.append([float(v) for v in p[1:4]])
                els.append(p[0])
            except ValueError:
                pass
    if not els:
        raise ValueError("no atoms")
    return lat, els, np.array(xyz) % 1.0


def distances(lat, xyz, rmax=6.0):
    cart = xyz @ lat
    sh = (
        np.array(
            [
                [i, j, k]
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                for k in (-1, 0, 1)
            ]
        )
        @ lat
    )
    d = cart[:, None, None, :] - cart[None, :, None, :] + sh[None, None]
    d = np.linalg.norm(d, axis=-1).ravel()
    return d[(d > 1e-6) & (d < rmax)]


def rdf(lat, xyz, bins=np.linspace(0, 6, 121)):
    h, _ = np.histogram(distances(lat, xyz), bins)
    r = 0.5 * (bins[1:] + bins[:-1])
    g = h / (r**2)
    return g / (np.linalg.norm(g) + 1e-12)


def grid(frac):
    f = np.asarray(frac).ravel() * 24
    return float(np.mean(np.abs(f - np.round(f)) < 0.005 * 24))


def crystal(rec):
    txt = rec["input"]
    m = re.search(r"Make a (\d+)x(\d+)x(\d+) supercell", txt)
    n = np.array([int(x) for x in m.groups()])
    body = txt.split("fractional coordinates) is:")[1].split("Make a")[0]
    lat, els, xyz = parse(body)
    sh = np.array(
        [
            [i, j, k]
            for i in range(n[0])
            for j in range(n[1])
            for k in range(n[2])
        ]
    )
    X = ((xyz[None] + sh[:, None]) / n).reshape(-1, 3)
    return lat * n[:, None], els * len(sh), X


def main():
    ag, cspf, out = sys.argv[1:4]
    test = {
        r["id"]: r
        for r in json.load(open(f"{ag}/data/xtal2glass80/test.json"))
    }
    ref, xr = {}, {}
    for i, r in test.items():
        ref[i] = parse(r["output"])
        lat, els, x = crystal(r)
        if Counter(els) == Counter(ref[i][1]):
            xr[i] = rdf(lat, x)
    print("crystal supercells matching the glass:", len(xr), "/", len(ref))
    res = {}

    def score(name, items):
        g, cx, cr, n = [], [], [], 0
        for i, lat, x in items:
            n += 1
            g.append(grid(x))
            v = rdf(lat, x)
            if i in xr:
                cx.append(float(v @ xr[i]))
            cr.append(float(v @ rdf(ref[i][0], ref[i][2])))
        g, cx, cr = map(np.array, (g, cx, cr))
        res[name] = dict(
            n=n,
            grid_median=float(np.median(g)),
            frac_grid_gt_0p5=float(np.mean(g > 0.5)),
            cos_xtal_median=float(np.median(cx)),
            frac_cos_xtal_gt_0p8=float(np.mean(cx > 0.8)),
            cos_ref_median=float(np.median(cr)),
        )
        print(name, res[name], flush=True)

    score("reference", [(i, ref[i][0], ref[i][2]) for i in ref])
    rows = json.load(open(cspf))["rows"]
    score(
        "ALIGNN-CSP",
        [
            (r["id"], np.array(r["lattice"]), np.array(r["frac"]) % 1.0)
            for r in rows
            if r.get("ok") and r["id"] in ref
        ],
    )
    for name, f in (
        ("AmorphGPT", "eval_e1_full.json"),
        ("AmorphGPT-X (Qwen)", "eval_xtal_full.json"),
        ("AmorphGPT-X (Mistral)", "eval_xtalm_full.json"),
    ):
        items = []
        for r in json.load(open(f"{ag}/runs/{f}"))["rows"]:
            if not (r.get("ok") and r.get("comp_match")):
                continue
            lat, els, x = parse(r["gen"])
            items.append((r["id"], lat, x))
        score(name, items)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
