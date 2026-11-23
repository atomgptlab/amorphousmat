#!/bin/bash
# Fig. 5 data: ALIGNN-CSP test-set eval, one worker per array task (GPU).
# Workers share the glasses via chunk claims; the last one merges.
# Run from the paper_figs folder: sbatch --array=0-5 scripts/jobs/fig_csp_eval.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 6:00:00
#SBATCH -J fig_csp_eval
#SBATCH -o logs/%x_%A_%a.out
umask 022
A=/data/kchoudh2/work/amorph
export PYTHONPATH=/data/kchoudh2/Software/env_agapi/alignn
$A/amorphgpt/venv_arm/bin/python scripts/eval_csp.py --checkpoint ${CKPT:-csp.pt} \
  --data $A/alignn_csp/data/aff80/test.json \
  --out ${WORK:-work}/csp_eval_test.json --seed $SLURM_ARRAY_TASK_ID
