"""Write ALIGNN-FF melt-quench task lists (JSON lines) from jarvis-tools data.

One line per crystal: {"id", "formula", "atoms"} as read by aff_mq.py.
AmorphMat used JARVIS-DFT 3D (``dft_3d``, 93,902 crystals, snapshot
jdft_3d-9-24-2025) and the Alexandria PBE convex hull (``alex_pbe_hull``,
the "Alex-hull" set); cells above 400 atoms are skipped by aff_mq.py.

    python make_tasks.py dft_3d jarvis_all.jsonl
    python make_tasks.py alex_pbe_hull alex_hull.jsonl
    python make_tasks.py dft_3d bench.jsonl --ids ../data/sciglass_dft.csv
"""

import argparse
import csv
import json

from jarvis.core.atoms import Atoms
from jarvis.db.figshare import data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", help="jarvis-tools dataset, e.g. dft_3d")
    ap.add_argument("out")
    ap.add_argument("--ids", help="CSV with a jid column to keep (optional)")
    a = ap.parse_args()
    keep = None
    if a.ids:
        keep = {r["jid"] for r in csv.DictReader(open(a.ids))}
    n = 0
    with open(a.out, "w") as fh:
        for e in data(a.dataset):
            i = str(e.get("jid", e.get("id")))
            if keep is not None and i not in keep:
                continue
            at = Atoms.from_dict(e["atoms"])
            fh.write(
                json.dumps(
                    {
                        "id": i,
                        "formula": at.composition.reduced_formula,
                        "atoms": e["atoms"],
                    }
                )
                + "\n"
            )
            n += 1
    print(f"wrote {n} tasks to {a.out}")


if __name__ == "__main__":
    main()
