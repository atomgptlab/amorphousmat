#!/bin/bash
# Figs. 5-6 data: ALIGNN-CSP showcase + timing, then the full test-set eval.
# Run from the paper_figs folder: sbatch scripts/jobs/fig_csp.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 4:00:00
#SBATCH -J fig_csp
#SBATCH -o logs/%x_%j.out
umask 022
A=/data/kchoudh2/work/amorph
export PYTHONPATH=/data/kchoudh2/Software/env_agapi/alignn
PY=$A/amorphgpt/venv_arm/bin/python
mkdir -p ${WORK:-work}
$PY scripts/csp_showcase.py --model ${CKPT:-csp.pt} --out ${WORK:-work}/csp_showcase.json --timing ${TIMING:-1,8,64} \
  JVASP-32:- JVASP-41:2.202 JVASP-151354:4.600 JVASP-97820:2.491
$PY scripts/eval_csp.py --checkpoint ${CKPT:-csp.pt} \
  --data $A/alignn_csp/data/aff80/test.json \
  --out ${WORK:-work}/csp_eval_test.json --batch 32
