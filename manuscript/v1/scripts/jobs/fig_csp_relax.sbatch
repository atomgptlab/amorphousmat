#!/bin/bash
# Fig. 5 data: ALIGNN-FF relaxation of the generated test glasses
# (8 shards on one GPU). sbatch --dependency=afterok:<fig_csp> ...
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=100G
#SBATCH -t 8:00:00
#SBATCH -J fig_csp_relax
#SBATCH -o logs/%x_%j.out
umask 022
A=/data/kchoudh2/work/amorph
singularity exec --nv --bind /data /data/shared/atomgpt.sif bash -lc "
source activate atomgptlab
export PYTHONPATH=/data/kchoudh2/work/align2jae/alignn_latest
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $SLURM_SUBMIT_DIR
seq 0 7 | xargs -P 8 -I{} python scripts/csp_relax.py \
  --eval ${WORK:-work}/csp_eval_test.json --data $A/alignn_csp/data/aff80/test.json \
  --refdir $A/alignn_ff_jarvis/matpes_pbe --model $A/alignn_ff_models/matpes_pbe \
  --shard {}/8 --out ${WORK:-work}/csp_relax_{}.jsonl"
