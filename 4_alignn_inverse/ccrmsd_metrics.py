"""ccRMSD of generated glasses vs the reference glass (atombench metric).

Per structure: d = max |AMD_k(gen) - AMD_k(ref)| (k = 100, AMD of
Widdowson & Kurlin, as in atombench); per model: ccRMSD = sqrt(mean d^2).
AMD ignores species, so every parsed output is scored; the subset with
the correct composition is reported as well.

    python ccrmsd_metrics.py <amorphgpt dir> <csp_eval_test.json> \
        out.json out.csv
"""

import csv
import json
import sys

import amd
import numpy as np

from llm_order_metrics import parse

K = 100


def amdv(lat, x):
    lat = np.asarray(lat, float)
    return amd.AMD(amd.PeriodicSet((np.asarray(x) % 1.0) @ lat, lat), K)


def stats(d):
    d = np.asarray(d)
    return dict(
        n=int(len(d)),
        ccrmsd=float(np.sqrt(np.mean(d**2))),
        median=float(np.median(d)),
    )


def main():
    ag, cspf, out, outcsv = sys.argv[1:5]
    test = json.load(open(f"{ag}/data/xtal2glass80/test.json"))
    ids = [r["id"] for r in test]
    ref = {r["id"]: parse(r["output"]) for r in test}
    A = {i: amdv(ref[i][0], ref[i][2]) for i in ids}
    per = {i: {} for i in ids}
    res = {}
    rng = np.random.default_rng(0)

    perm = rng.permutation(len(ids))
    while np.any(perm == np.arange(len(ids))):
        perm = rng.permutation(len(ids))
    for i, j in zip(ids, perm):
        per[i]["randglass"] = float(np.abs(A[ids[j]] - A[i]).max())
    for i in ids:
        lat, _, x = ref[i]
        xr = rng.random(x.shape)
        per[i]["gas"] = float(np.abs(amdv(lat, xr) - A[i]).max())
    res["Random other glass"] = stats([per[i]["randglass"] for i in ids])
    res["Random positions"] = stats([per[i]["gas"] for i in ids])

    d = []
    for r in json.load(open(cspf))["rows"]:
        if r.get("ok") and r["id"] in A:
            v = float(np.abs(amdv(r["lattice"], r["frac"]) - A[r["id"]]).max())
            per[r["id"]]["csp"] = v
            d.append(v)
    res["ALIGNN-CSP"] = stats(d)
    print("ALIGNN-CSP", res["ALIGNN-CSP"], flush=True)

    for name, key, f in (
        ("AmorphGPT", "agpt", "eval_e1_full.json"),
        ("AmorphGPT-X (Qwen)", "agptx_qwen", "eval_xtal_full.json"),
        ("AmorphGPT-X (Mistral)", "agptx_mistral", "eval_xtalm_full.json"),
    ):
        d_all, d_cm, bad = [], [], 0
        for r in json.load(open(f"{ag}/runs/{f}"))["rows"]:
            if not r.get("ok") or r["id"] not in A:
                continue
            try:
                lat, _, x = parse(r["gen"])
                v = float(np.abs(amdv(lat, x) - A[r["id"]]).max())
            except Exception:
                bad += 1
                continue
            if not np.isfinite(v):
                bad += 1
                continue
            per[r["id"]][key] = v
            d_all.append(v)
            if r.get("comp_match"):
                d_cm.append(v)
        res[name] = dict(all=stats(d_all), comp_match=stats(d_cm), bad=bad)
        print(name, res[name], flush=True)

    json.dump(dict(k=K, models=res), open(out, "w"), indent=1)
    cols = ["csp", "agpt", "agptx_qwen", "agptx_mistral", "randglass", "gas"]
    with open(outcsv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id"] + [f"ccrmsd_{c}" for c in cols])
        for i in ids:
            w.writerow([i] + [per[i].get(c, "") for c in cols])


if __name__ == "__main__":
    main()
