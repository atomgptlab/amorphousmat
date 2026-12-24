"""Language-model baselines (AtomGPT-Inverse, AtomGPT-Inverse-X) on the
test set.

Reads the eval_amorph.py results of the three fine-tuned LLMs and the
order metrics of llm_order_metrics.py, adds the per-glass RDF cosines of
the two crystal-prompted models to data/csp_test_metrics.csv, and writes
data/llm_stats.json (Table S5, Fig. 5b). ccRMSD (atombench; AMD k=100)
comes from data/ccrmsd_test.csv (scripts/ccrmsd_metrics.py), over all
parsed outputs and without HS (JVASP-7565), whose reference glass has a
density of 0.006 g/cm3.

    python scripts/llm_metrics.py --e1 eval_e1_full.json \
        --xq eval_xtal_full.json --xm eval_xtalm_full.json \
        --order order_metrics.json
"""

import argparse
import csv
import json
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


CC_EXCLUDE = {"JVASP-7565"}
CC_COL = {
    "ALIGNN-CSP": "ccrmsd_csp",
    "AmorphGPT": "ccrmsd_agpt",
    "AmorphGPT-X (Qwen)": "ccrmsd_agptx_qwen",
    "AmorphGPT-X (Mistral)": "ccrmsd_agptx_mistral",
    "Random other glass": "ccrmsd_randglass",
    "Random positions": "ccrmsd_gas",
}


def ccrmsd():
    rows = list(csv.DictReader(open(os.path.join(DATA, "ccrmsd_test.csv"))))
    out = {}
    for name, c in CC_COL.items():
        v = np.array(
            [float(r[c]) for r in rows if r[c] and r["id"] not in CC_EXCLUDE]
        )
        out[name] = dict(
            n=int(len(v)),
            ccrmsd=float(np.sqrt(np.mean(v**2))),
            median=float(np.median(v)),
        )
    return out


def summary(rows):
    ok = [r for r in rows if r.get("ok")]
    cm = [r for r in ok if r.get("comp_match")]
    err = np.array([abs(r["rho_gen"] / r["rho_target"] - 1) * 100 for r in ok])
    return dict(
        n=len(rows),
        parse_rate=len(ok) / len(rows),
        comp_match=len(cm) / len(rows),
        rho_median_ae_pct=float(np.median(err)),
        rho_within10=float(np.mean(err < 10)),
        rdf_cos_median=float(np.median([r["rdf_cos"] for r in cm])),
        dmin_lt1=float(np.mean([r["dmin"] < 1 for r in ok])),
    )


def main():
    ap = argparse.ArgumentParser()
    for k in ("e1", "xq", "xm", "order"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    order = json.load(open(a.order))
    models = {
        "AmorphGPT": (a.e1, "rdf_cos_agpt", "Qwen3-4B", "formula + density"),
        "AmorphGPT-X (Qwen)": (
            a.xq,
            "rdf_cos_agptx_qwen",
            "Qwen3-4B",
            "crystal + supercell",
        ),
        "AmorphGPT-X (Mistral)": (
            a.xm,
            "rdf_cos_agptx_mistral",
            "Mistral-7B",
            "crystal + supercell",
        ),
    }
    path = os.path.join(DATA, "csp_test_metrics.csv")
    table = list(csv.DictReader(open(path)))
    out = {}
    for name, (f, colname, base, prompt) in models.items():
        rows = json.load(open(f))["rows"]
        s = summary(rows)
        s.update(
            base=base,
            prompt=prompt,
            grid_gt_half=order[name]["frac_grid_gt_0p5"],
        )
        out[name] = s
        cos = {
            r["id"]: r["rdf_cos"]
            for r in rows
            if r.get("ok") and r.get("comp_match")
        }
        for t in table:
            t[colname] = cos.get(t["id"], "")
    dm = np.array([float(t["dmin"]) for t in table if t["dmin"]])
    out["ALIGNN-CSP"] = dict(
        n=len(table),
        parse_rate=1.0,
        comp_match=1.0,
        rdf_cos_median=float(np.median([float(t["rdf_cos"]) for t in table])),
        rho_median_ae_pct=float(
            np.median(
                [
                    abs(float(t["rho_gen"]) / float(t["rho_target"]) - 1) * 100
                    for t in table
                ]
            )
        ),
        dmin_lt1=float(np.mean(dm < 1)),
        base="ALIGNN (3.8M)",
        prompt="composition + density",
        grid_gt_half=order["ALIGNN-CSP"]["frac_grid_gt_0p5"],
    )
    cc = ccrmsd()
    for name in CC_COL:
        if name in out:
            out[name]["ccrmsd"] = cc[name]
    out["ccrmsd_baselines"] = {
        k: cc[k] for k in ("Random other glass", "Random positions")
    }
    out["reference_grid_gt_half"] = order["reference"]["frac_grid_gt_0p5"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    json.dump(out, open(os.path.join(DATA, "llm_stats.json"), "w"), indent=1)
    write_table(out)
    for k, v in out.items():
        print(k, v)


def write_table(out):
    """Table S5 rows (tables/tab_llm.tex)."""
    rows = [
        ("ALIGNN-CSP", "ALIGNN-Inverse"),
        ("AmorphGPT", "AtomGPT-Inverse"),
        ("AmorphGPT-X (Qwen)", "AtomGPT-Inverse-X"),
        ("AmorphGPT-X (Mistral)", "AtomGPT-Inverse-X"),
    ]
    path = os.path.join(DATA, "..", "tables", "tab_llm.tex")
    with open(path, "w") as fh:
        for key, name in rows:
            s = out[key]
            comp = 100 * s["comp_match"]
            comp = f"{comp:.1f}" + ("$^a$" if key == "ALIGNN-CSP" else "")
            if key != "ALIGNN-CSP":
                name = f"{name} ({s['base']})"
            fh.write(
                f"{name} & {s['prompt']} & "
                f"{100 * s['parse_rate']:.1f} & {comp} & "
                f"{s['rho_median_ae_pct']:.1f} & "
                f"{100 * s['dmin_lt1']:.1f} & "
                f"{s['ccrmsd']['ccrmsd']:.2f} & "
                f"{s['rdf_cos_median']:.2f} & "
                f"{100 * s['grid_gt_half']:.1f} \\\\\n"
            )


if __name__ == "__main__":
    main()
