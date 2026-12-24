# 4. ALIGNN-Inverse (diffusion) and language-model baselines

Data: ALIGNN-FF glasses from JARVIS crystals whose relaxation converged, ≤ 80
atoms, density 0.5–1.3 × the parent crystal; split by reduced formula into
13,058 train / 736 validation / 704 test glasses.

```bash
python build_split.py --runs <ALIGNN-FF runs> --out data/aff80   # formula-disjoint split + LLM text data
python build_csp_data.py --split <split dir> --runs <ALIGNN-FF runs> --out data/aff80
bash train.sh                    # alignn.inverse.train_csp, 200 epochs
python amorphize.py JVASP-97820 -n 16 --out glasses   # sample from a crystal
```

Evaluation on the test set (Fig. S2, Table S6):

```bash
python eval_csp.py --checkpoint best_model.pt --data data/aff80/test.json --out csp_eval_test.json
python csp_relax.py --eval csp_eval_test.json --data data/aff80/test.json --refdir <ALIGNN-FF runs> --model <alignn-ff model> --out csp_relax.json
python csp_metrics.py --eval csp_eval_test.json --data data/aff80/test.json --relax csp_relax.json --agpt <LLM eval json> --out ../data/csp_test_metrics.csv
python ccrmsd_metrics.py <LLM folder> csp_eval_test.json ccrmsd.json ../data/ccrmsd_test.csv
python llm_order_metrics.py <LLM folder> csp_eval_test.json ../data/llm_order_metrics.json
python llm_metrics.py --e1 <eval> --xq <eval> --xm <eval> --order ../data/llm_order_metrics.json  # Table S6
python csp_showcase.py JVASP-32 JVASP-41:2.202 JVASP-151354:4.6 JVASP-97820:2.491 \
    --model best_model.pt --out ../data/csp_showcase.json    # Fig. 4 data
```

`amorphize.py` downloads the released checkpoint if `--model` /
`AMORPHMAT_MODEL` is not set. The paper results use the best-validation
checkpoint from epoch 127 of the 200-epoch run, which is the one on Figshare.

Language-model baselines (AtomGPT-Inverse): [`llm_baselines/`](llm_baselines).
