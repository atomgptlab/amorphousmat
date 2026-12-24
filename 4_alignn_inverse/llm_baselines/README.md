# AtomGPT-Inverse language-model baselines

Fine-tuned language models that write a glass as text (lattice lengths,
angles, one line per atom with fractional coordinates), trained on the same
split as ALIGNN-Inverse. LoRA rank 16, α = 16, learning rate 2e-4,
effective batch 8, one epoch, 4096 tokens; greedy decoding.

```bash
pip install transformers peft accelerate bitsandbytes
# formula + density -> glass (AtomGPT-Inverse), data from ../build_split.py
python train_llm.py --backend hf --base unsloth/Qwen3-4B-Base \
    --data data/aff80 --output runs/qwen3_4b_aff80 --epochs 1 --lr 2e-4 \
    --batch 2 --grad-accum 4 --max-len 4096
# parent crystal + supercell -> glass (AtomGPT-Inverse-X)
python build_xtal2glass.py --src data/aff80 --out data/xtal2glass80 \
    --runs <ALIGNN-FF runs> --jarvis jarvis_all.jsonl
python train_llm.py --backend hf --base unsloth/Qwen3-4B-Base \
    --data data/xtal2glass80 --output runs/qwen3_4b_xtal2glass --epochs 1 \
    --lr 2e-4 --batch 2 --grad-accum 4 --max-len 4096
python eval_amorph.py --adapter runs/qwen3_4b_aff80/final \
    --data data/aff80/test.json --out eval_e1_full.json --limit 0 --batch 16
```

Use `--base mistralai/Mistral-7B-v0.1` (or the 4-bit unsloth variant) for
the Mistral-7B model. The outputs feed `../llm_order_metrics.py`,
`../ccrmsd_metrics.py` and `../llm_metrics.py`.
