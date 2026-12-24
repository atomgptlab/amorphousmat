#!/bin/bash
# DFT melt-quench (dft-md protocol) + ISIF=3 relax on CPU (32 ranks, Gamma-only VASP).
#   cd runs/<name> && sbatch ../../run_meltquench.sbatch
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=60G
#SBATCH -t 14-00:00:00
#SBATCH -J glass
#SBATCH -o slurm-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
ulimit -s unlimited
VASP="mpirun --bind-to none -np $SLURM_NTASKS ${VASP_GAM:-vasp_gam}"
K=${VDW_KERNEL:-vdw_kernel.bindat}
[ -f vdw_kernel.bindat ] || cp $K .
grep -q "^NCORE" INCAR || echo "NCORE = 4" >> INCAR
if [ ! -f md_done ]; then
  echo "MD start $(hostname) $(date)"; t0=$(date +%s)
  $VASP > vasp.out 2>&1
  echo "wall_seconds $(($(date +%s)-t0))" > wall_time.txt
  [ "$(grep -c "T=" OSZICAR)" -ge 2500 ] && touch md_done || { echo "MD incomplete"; exit 1; }
fi
mkdir -p relax && cd relax
if [ ! -f wall_time.txt ]; then
  bash ../../../setup_relax.sh
  echo "NCORE = 4" >> INCAR
  cp ../vdw_kernel.bindat .
  echo "relax start $(date)"; t0=$(date +%s)
  $VASP > vasp.out 2>&1
  echo "wall_seconds $(($(date +%s)-t0))" > wall_time.txt
fi
echo "done $(date)"
