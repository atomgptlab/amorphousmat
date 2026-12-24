#!/bin/bash
# Run NPT stage then relax inside <run>/npt_<tag>.  CPU: sbatch -p cpu -n 32 ...;
# GPU: sbatch -p gpu --gres=gpu:1 -c 20 ... (MODE=gpu)
#SBATCH -N 1
#SBATCH -t 14-00:00:00
#SBATCH -J nptg
#SBATCH -o slurm-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
ulimit -s unlimited
if [ "$MODE" = gpu ]; then
  # GPU build of VASP (vasp_std, OpenACC); set VASP_GPU_CMD for your system
  export OMP_NUM_THREADS=4
  VASP=${VASP_GPU_CMD:-"mpirun -np 1 vasp_std"}
else
  export OMP_NUM_THREADS=1
  VASP="mpirun --bind-to none -np $SLURM_NTASKS ${VASP_GAM:-vasp_gam}"
  NC="NCORE = 4"
fi
if [ ! -f npt_done ]; then
  [ -n "$NC" ] && { grep -q "^NCORE" INCAR || echo "$NC" >> INCAR; }
  echo "NPT start $(hostname) $(date)"; t0=$(date +%s)
  $VASP > vasp.out 2>&1
  echo "wall_seconds $(($(date +%s)-t0))" > wall_time.txt
  [ "$(grep -c "T=" OSZICAR)" -ge "$(cat nsw_target)" ] && touch npt_done || { echo "NPT incomplete"; exit 1; }
fi
cd relax
if [ ! -f wall_time.txt ]; then
  cp ../CONTCAR POSCAR
  [ -n "$NC" ] && { grep -q "^NCORE" INCAR || echo "$NC" >> INCAR; }
  echo "relax start $(date)"; t0=$(date +%s)
  $VASP > vasp.out 2>&1
  echo "wall_seconds $(($(date +%s)-t0))" > wall_time.txt
fi
echo "done $(date)"
