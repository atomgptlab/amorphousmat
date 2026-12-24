# Structures of the 110 SciGlass benchmark glasses

One folder per glass, `<formula>_<JARVIS-DFT id>`, for each method:

| Path | Structure |
|---|---|
| `dft/<glass>/POSCAR_initial` | Starting cell: JARVIS-DFT crystal repeated to at least ~9 Å per side (60–160 atoms) |
| `dft/<glass>/POSCAR_final` | DFT (VASP, OptB88vdW) melt-quench (6000 → 300 K in 5 ps, NVT) followed by relaxation of cell and positions |
| `alignn_ff/<glass>/POSCAR_initial` | Same starting cell |
| `alignn_ff/<glass>/POSCAR_final` | ALIGNN-FF (MatPES-PBE) melt-quench with the same schedule, followed by FIRE relaxation with a variable cell |

Densities of the final structures are those in `../../sciglass_dft.csv`
(`rho_dft`) and `../../aff_sciglass.csv` (`rho_relaxed`); experimental
SciGlass densities are in the same tables. Only coordinates are given here
(plain POSCAR format, no energies or other calculation outputs).
