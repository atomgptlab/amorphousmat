"""Bar chart: glass-density MAE vs SciGlass for universal MLFFs, ALIGNN-FF,
DFT and the parent-crystal baseline on the 110 benchmark glasses, sorted
by decreasing MAE. Every model with all 110 glasses finished is shown.
Input: data/uff_summary.csv, MAE in g/cm3 (multiple_uff_bench/collect.py).
Output: figures/fig_uff_bar.{pdf,png}
"""

import csv
import os
import sys

from figstyle import AFF, DATA, DFT, FIG, GREY, INK, LIGHT, MUTED, VIOLET
from figstyle import clean, plt

MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 110
NAME = {
    "alignn-ff-matpes-pbe": "ALIGNN-FF",
    "m3gnet-matpes-pbe": "M3GNet-MatPES",
    "tensornet-matpes-pbe": "TensorNet-MatPES",
    "chgnet-0.3": "CHGNet 0.3",
    "mace-mp-0": "MACE-MP-0",
    "mace-mpa-0": "MACE-MPA-0",
    "mace-omat-0": "MACE-OMAT-0",
    "sevennet-0": "SevenNet-0",
    "sevennet-l3i5": "SevenNet-l3i5",
    "sevennet-mf-ompa": "SevenNet-MF-ompa",
    "orb-v2": "ORB v2",
    "orb-v3-cons-inf-mpa": "ORB v3 (MPA)",
    "orb-v3-cons-inf-omat": "ORB v3 (OMat)",
    "mattersim-1m": "MatterSim 1M",
    "mattersim-5m": "MatterSim 5M",
    "nequip-oam-l": "NequIP-OAM-L",
    "nequip-oam-xl": "NequIP-OAM-XL",
    "allegro-oam-l": "Allegro-OAM-L",
    "pet-oam-xl": "PET-OAM-XL",
    "grace-2l-oam": "GRACE-2L-OAM",
    "grace-1l-oam": "GRACE-1L-OAM",
    "uma-s-1p2p1": "UMA-S 1.2.1",
    "uma-m-1p1": "UMA-M 1.1",
    "dft-pbe": "DFT (OptB88vdW)",
    "parent-crystal": "Parent crystal",
}


def colour(m):
    if m == "alignn-ff-matpes-pbe":
        return AFF
    if m == "dft-pbe":
        return DFT
    if m == "parent-crystal":
        return LIGHT
    if "matpes" in m:
        return VIOLET
    return GREY


S = [
    s
    for s in csv.DictReader(open(os.path.join(DATA, "uff_summary.csv")))
    if s["model"] in NAME and int(s["n_done"]) >= MIN
]
S.sort(key=lambda s: -float(s["mae_gcc"]))  # decreasing MAE, top to bottom
n = len(S)
fig, ax = plt.subplots(figsize=(3.6, 0.2 * n + 1.4))
y = range(n)[::-1]
mae = [float(s["mae_gcc"]) for s in S]
ax.barh(
    list(y),
    mae,
    height=0.72,
    color=[colour(s["model"]) for s in S],
    edgecolor="white",
    lw=1,
)
for yi, s, v in zip(y, S, mae):
    ax.text(
        v + 0.004,
        yi,
        f"{v:.3f}",
        va="center",
        fontsize=6.8,
        color=INK if s["model"] == "alignn-ff-matpes-pbe" else MUTED,
    )
ax.set_yticks(list(y))
ax.set_yticklabels([NAME[s["model"]] for s in S])
for t, s in zip(ax.get_yticklabels(), S):
    if s["model"] == "alignn-ff-matpes-pbe":
        t.set_fontweight("bold")
        t.set_color(INK)
ax.set_xlabel(r"Density MAE vs SciGlass (g cm$^{-3}$)")
ax.set_xlim(0, max(mae) * 1.15)
ax.set_ylim(-0.6, n - 0.4)
clean(ax)
ax.grid(axis="y", visible=False)
handles = [
    plt.Rectangle((0, 0), 1, 1, color=c)
    for c in (AFF, VIOLET, GREY, DFT, LIGHT)
]
ax.legend(
    handles,
    [
        "ALIGNN-FF (MatPES-PBE)",
        "Other MLFFs, MatPES-PBE",
        "Other MLFFs, MPtrj/OMat/Alex",
        "DFT",
        "Crystal baseline",
    ],
    loc="upper center",
    bbox_to_anchor=(0.35, -0.09),
    ncol=2,
    fontsize=6.5,
    handlelength=1,
    columnspacing=1.0,
)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"fig_uff_bar.{ext}"))
print(f"{n} bars; best {NAME[S[-1]['model']]} {mae[-1]:.3f} g/cm3")
