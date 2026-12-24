# AmorphousMat

Code and data for **AmorphousMat: A Large-Scale Amorphous Materials Database
with Crystal-to-Glass Generative Modeling** (J. Lee, K. Zhang, K. Choudhary).

- **AmorphMat**: 202,741 melt-quenched glasses made with ALIGNN-FF from
  JARVIS-DFT (92,992) and Alexandria convex-hull ("Alex-hull", 109,749)
  crystals.
- **Benchmark**: DFT (OptB88vdW) and ALIGNN-FF melt-quench densities against
  SciGlass for 110 glasses (density MAE 0.21 g cm⁻³ for both), and 14 further
  universal force fields with the same protocol.
- **ALIGNN-Inverse**: a diffusion model trained on AmorphMat that generates a
  glass from a composition in about 50 s on one GPU. Checkpoint:
  [doi:10.6084/m9.figshare.35492209](https://doi.org/10.6084/m9.figshare.35492209).
- **Web app**: <https://atomgpt.org/amorphous>

## Quick start: generate a glass

```bash
pip install alignn          # >= 2026.11.2 (includes alignn.inverse)
python 5_inference/generate_glass.py              # Na2Si2O5 (JVASP-97820)
python 5_inference/generate_glass.py --jid JVASP-32 -n 4 --out al2o3
```

The script downloads the checkpoint from Figshare (cached in
`~/.cache/amorphousmat`), takes the JARVIS-DFT crystal, builds a cell of up to
80 atoms with its composition and writes one POSCAR per generated glass. With
`--density` it conditions on a target density; without it the model picks
the density itself. On a CPU one 72-atom glass takes about 6 min.

## Pipeline

| Step | Folder | What it does |
|---|---|---|
| 1 | [`1_sciglass_jarvis`](1_sciglass_jarvis) | Download SciGlass and JARVIS-DFT; match SciGlass compositions to JARVIS-DFT crystals |
| 2 | [`2_dft_meltquench`](2_dft_meltquench) | VASP inputs and job scripts for the DFT melt-quench and relaxation; DFT vs SciGlass tables |
| 3 | [`3_alignnff_meltquench`](3_alignnff_meltquench) | ALIGNN-FF melt-quench (SciGlass benchmark and the AmorphMat database); universal force-field benchmark |
| 4 | [`4_alignn_inverse`](4_alignn_inverse) | Training data, training, sampling and evaluation of ALIGNN-Inverse; language-model baselines |
| 5 | [`5_inference`](5_inference) | Generate glasses with the released checkpoint |
| 6 | [`6_analysis`](6_analysis) | Figures and tables of the paper from `data/` |

`data/` holds the result tables the figures are made from and, in
`data/structures/benchmark110/`, the initial and final DFT and ALIGNN-FF
structures of the 110 benchmark glasses; `figures/` holds the
figures they produce. Every figure can be remade without any simulation:

```bash
pip install matplotlib ase numpy
for f in plot_parity fig1_workflow fig3_structure fig4_database \
         fig5_generative fig6_showcase fig_uff_bar toc_graphic make_tables; do
  python 6_analysis/$f.py
done
```

| Paper figure / table | Script | Input in `data/` |
|---|---|---|
| Fig. 1 workflow | `fig1_workflow.py` | `density_stats.json`, `db_stats.json`, `csp_stats.json`, `csp_showcase.json` |
| Fig. 2 density vs SciGlass, force fields | `plot_parity.py` | `sciglass_dft.csv`, `aff_sciglass.csv`, `uff_sciglass_bench.csv`, `uff_gpu_hours_bench.csv` |
| Fig. 3 AmorphMat database | `fig4_database.py` | `amorphmat_db.csv.gz` |
| Fig. 4 crystal-to-glass generation | `fig6_showcase.py` | `csp_showcase.json`, `amorphmat_db.csv.gz` |
| Fig. S1 local structure | `fig3_structure.py` | `struct_dft_aff.json` |
| Fig. S2 generative models, test set | `fig5_generative.py` | `csp_test_metrics.csv`, `ccrmsd_test.csv` |
| TOC graphic | `toc_graphic.py` | `csp_showcase.json` |
| Tables S1–S6 | `make_tables.py` | CSV and JSON files above |
| All force fields (incl. those not in Fig. 2d) | `fig_uff_bar.py` | `uff_summary.csv` |

## Installation

- Steps 3–6: `pip install alignn` (pulls `jarvis-tools`, `torch`, `ase`).
- Step 4 language-model metrics: `pip install amd` (average minimum
  distance, for ccRMSD).
- Universal force-field benchmark: each model's own package (see
  `3_alignnff_meltquench/mlff_benchmark/uff_mq.py`).
- Step 2 needs a VASP licence. POTCAR files are not included; point
  `VASP_PP_PATH` to your PBE PAW set.

## Data and licences

Code: [Apache License 2.0](LICENSE).

SciGlass data: © EPAM Systems, [Open Database License (ODbL)
v1.0](https://opendatacommons.org/licenses/odbl/1-0/), from
<https://github.com/epam/SciGlass> (CSV conversion:
<https://github.com/drcassar/SciGlass>). The SciGlass-derived tables in
`data/` are released under the ODbL v1.0; see
[`data/SCIGLASS_ODbL_NOTICE.md`](data/SCIGLASS_ODbL_NOTICE.md).
JARVIS-DFT and Alexandria structures are obtained through `jarvis-tools`.

`manuscript/v1/` is an earlier snapshot of the manuscript and is kept for
reference.
