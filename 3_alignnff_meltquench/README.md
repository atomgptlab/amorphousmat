# 3. ALIGNN-FF melt-quench and the AmorphMat database

Same starting cells and temperature schedule as DFT, with Berendsen NVT
(20 fs) in ASE, then FIRE with a variable cell to 0.05 eV/Å (≤ 1000 steps).
The model is ALIGNN-FF trained on MatPES-PBE (`alignn` pretrained models).

```bash
python make_tasks.py dft_3d jarvis_all.jsonl            # 93,902 crystals
python make_tasks.py alex_pbe_hull alex_hull.jsonl      # Alex-hull
python make_tasks.py dft_3d bench.jsonl --ids ../data/sciglass_dft.csv
# one task per call (run as a job array over --index):
python aff_mq.py --tasks bench.jsonl --index 0 --model <alignn-ff model dir> \
    --outdir runs --device cuda
python collect_results.py runs                          # -> data/*.csv
```

- `mq_dftmatch.py`, `npt_stage.py`: reproduction-set runs and the NPT stage.
- `compare_aff.py`, `structure_dft_vs_aff.py`: ALIGNN-FF vs DFT glasses
  (g(r), coordination, bond angles; Fig. S1 data).
- `mlff_benchmark/uff_mq.py`: the same protocol for 14 other universal force
  fields (`--model`, see `CALCS`); `mlff_benchmark/collect.py` gathers the
  results into `data/uff_summary.csv` and `data/uff_sciglass_bench.csv`.
