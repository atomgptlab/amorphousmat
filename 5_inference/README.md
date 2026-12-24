# 5. Inference with the released ALIGNN-Inverse model

```bash
pip install alignn
python generate_glass.py                    # Na2Si2O5 glass from JVASP-97820
python generate_glass.py -n 16 --out na2si2o5
python generate_glass.py --jid JVASP-41 --density 2.20
```

The checkpoint (`best_model.pt`, `config.json`, `ids_train_val_test.json`)
is downloaded once from
[doi:10.6084/m9.figshare.35492209](https://doi.org/10.6084/m9.figshare.35492209).
Generated Na₂Si₂O₅ densities in the paper: median 2.42 g cm⁻³ over 16
samples (SciGlass 2.49 g cm⁻³).
