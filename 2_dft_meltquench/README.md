# 2. DFT melt-quench (VASP, OptB88vdW)

Protocol: JARVIS crystal repeated to at least ~9 Å per side (60–160 atoms) at
the crystal density; Nosé NVT at Γ, 6000 → 300 K linearly over 2500 × 2 fs;
then a full relaxation (cell shape, volume, positions; cutoff 1.3 × ENMAX,
forces < 0.01 eV/Å, ≤ 300 ionic steps). `inputs/` has the INCAR templates.

```bash
export VASP_PP_PATH=/path/to/potpaw_PBE      # not included (VASP licence)
python prep_sciglass.py ../1_sciglass_jarvis/sciglass_jarvis_matches.csv \
    ../1_sciglass_jarvis/dft_3d.json runs    # runs/<name>/{INCAR,POSCAR,KPOINTS,POTCAR}
cd runs/<name> && sbatch ../../run_meltquench.sbatch   # MD, then relax/ via setup_relax.sh
python dft_tables.py                         # DFT vs SciGlass tables -> data/
```

`prep_md.py` rebuilds the inputs of the seven-system reproduction set from
the Amorphous-DB release; `setup_npt.sh` / `run_npt.sbatch` run the optional
constant-pressure stage; `cmp_glass.py` compares a quenched structure with a
reference (RDF, coordination). Set `VASP_GAM` and `VDW_KERNEL` for your
installation. VASP output files are not distributed here.
