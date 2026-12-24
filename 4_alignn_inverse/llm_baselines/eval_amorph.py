"""Evaluate an AmorphGPT LoRA model on held-out (formula, density) prompts.

For each test record: generate a structure (greedy), parse it, and compare
with the ALIGNN-FF glass: parse rate, exact composition match, density error
of the generated cell, shortest interatomic distance (overlaps), and the
cosine similarity of the total RDF (0-6 A) to the reference glass.

    python eval_amorph.py --adapter runs/x/final --data data/aff80/test.json
        --out eval.json --limit 0 --batch 16   (limit 0 = whole test set)
"""

import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ALPACA = "### Instruction:\n{}\n### Input:\n{}\n### Output:\n"
AMU_A3 = 1.66053906660
MASS = dict(
    H=1.008,
    He=4.0026,
    Li=6.94,
    Be=9.0122,
    B=10.81,
    C=12.011,
    N=14.007,
    O=15.999,
    F=18.998,
    Ne=20.18,
    Na=22.99,
    Mg=24.305,
    Al=26.982,
    Si=28.085,
    P=30.974,
    S=32.06,
    Cl=35.45,
    Ar=39.948,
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
    Kr=83.798,
    Rb=85.468,
    Sr=87.62,
    Y=88.906,
    Zr=91.224,
    Nb=92.906,
    Mo=95.95,
    Tc=98.0,
    Ru=101.07,
    Rh=102.91,
    Pd=106.42,
    Ag=107.87,
    Cd=112.41,
    In=114.82,
    Sn=118.71,
    Sb=121.76,
    Te=127.6,
    I=126.9,
    Xe=131.29,
    Cs=132.91,
    Ba=137.33,
    La=138.91,
    Ce=140.12,
    Pr=140.91,
    Nd=144.24,
    Pm=145.0,
    Sm=150.36,
    Eu=151.96,
    Gd=157.25,
    Tb=158.93,
    Dy=162.5,
    Ho=164.93,
    Er=167.26,
    Tm=168.93,
    Yb=173.05,
    Lu=174.97,
    Hf=178.49,
    Ta=180.95,
    W=183.84,
    Re=186.21,
    Os=190.23,
    Ir=192.22,
    Pt=195.08,
    Au=196.97,
    Hg=200.59,
    Tl=204.38,
    Pb=207.2,
    Bi=208.98,
    Th=232.04,
    Pa=231.04,
    U=238.03,
    Np=237.0,
    Pu=244.0,
    Ac=227.0,
)


def parse(text):
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    a, b, c = [float(x) for x in lines[0].split()[:3]]
    al, be, ga = np.radians([float(x) for x in lines[1].split()[:3]])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    lat = np.array(
        [
            [a, 0, 0],
            [b * np.cos(ga), b * np.sin(ga), 0],
            [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 1e-9))],
        ]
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


def density(lat, els):
    return AMU_A3 * sum(MASS.get(e, 0) for e in els) / abs(np.linalg.det(lat))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/Qwen3-4B-Base")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all records")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=2400)
    ap.add_argument(
        "--shard",
        default="0/1",
        help="k/n: generate only records k, k+n, ... (scored on 0/1)",
    )
    a = ap.parse_args()

    recs = json.load(open(a.data))
    if a.limit > 0:
        recs = recs[: a.limit]
    # longest prompts first so each batch has similar lengths
    recs = sorted(recs, key=lambda r: -len(r["input"]))
    rows = []
    # generations are appended to <out>.gens.jsonl after every batch, so a
    # restarted run resumes where it stopped
    gpath = a.out + ".gens.jsonl"
    done = {}
    if os.path.exists(gpath):
        for ln in open(gpath):
            if ln.strip():
                d = json.loads(ln)
                done[d["id"]] = d["gen"]
    print(f"resuming with {len(done)} saved generations", flush=True)
    k, n = [int(x) for x in a.shard.split("/")]
    todo = [r for r in recs[k::n] if r["id"] not in done]
    if todo:
        tok = AutoTokenizer.from_pretrained(a.base)
        tok.pad_token = tok.pad_token or tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            a.base, dtype=torch.bfloat16, device_map={"": 0}
        )
        model = PeftModel.from_pretrained(model, a.adapter).eval()

    for s0 in range(0, len(todo), a.batch):
        chunk = todo[s0 : s0 + a.batch]
        ids = tok(
            [ALPACA.format(r["instruction"], r["input"]) for r in chunk],
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=a.max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        n0 = ids["input_ids"].shape[1]
        with open(gpath, "a") as f:
            for k, r in enumerate(chunk):
                gen = (
                    tok.decode(out[k][n0:], skip_special_tokens=True)
                    .split("###")[0]
                    .strip()
                )
                done[r["id"]] = gen
                f.write(json.dumps(dict(id=r["id"], gen=gen)) + "\n")
        print(f"generated {len(done)}/{len(recs)}", flush=True)
    if n > 1:
        return
    for i, r in enumerate(recs):
        gen = done[r["id"]]
        row = dict(id=r["id"], rho_target=r["rho"])
        try:
            tl, te, tx = parse(r["output"])
            gl, ge, gx = parse(gen)
            row.update(
                ok=True,
                comp_match=Counter(ge) == Counter(te),
                natoms=len(ge),
                natoms_target=len(te),
                rho_gen=density(gl, ge),
                dmin=float(distances(gl, gx).min()),
                dmin_ref=float(distances(tl, tx).min()),
                rdf_cos=float(rdf(gl, gx) @ rdf(tl, tx)),
            )
        except Exception as e:
            row.update(ok=False, error=str(e)[:200])
        row["gen"] = gen
        rows.append(row)
        print(i, {k: v for k, v in row.items() if k != "gen"}, flush=True)

    ok = [x for x in rows if x["ok"]]
    s = dict(n=len(rows), parse_rate=len(ok) / len(rows))
    if ok:
        err = [abs(x["rho_gen"] / x["rho_target"] - 1) * 100 for x in ok]
        s.update(
            comp_match=np.mean([x["comp_match"] for x in ok]),
            rho_err_median_pct=float(np.median(err)),
            rho_err_mean_pct=float(np.mean(err)),
            rdf_cos_mean=float(np.mean([x["rdf_cos"] for x in ok])),
            dmin_median=float(np.median([x["dmin"] for x in ok])),
            frac_dmin_below_1A=float(np.mean([x["dmin"] < 1.0 for x in ok])),
        )
    json.dump(dict(summary=s, rows=rows), open(a.out, "w"), indent=1)
    print("=== summary ===")
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
