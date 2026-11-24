#!/bin/bash
# Prepare, on the atomgptlab login node and as your own user, the ALIGNN-FF follow-up
# jobs for the SciGlass glasses. Nothing is submitted. Reads the run root only; writes
# ~/amorph_jobs/aff/. Copy aff_mq.py, aff_relax_more.py and aff_check_model.py next
# to this script first.
#
#   bash aff_followup.sh            then, to submit:   bash ~/amorph_jobs/aff/submit.sh
#
# Jobs (gpu partition, one GB10 each):
#   check       energies of the 351 published ALIGNN-FF glasses with your MatPES-PBE
#               weights; the other jobs start only if they match (afterok; see aff_check_model.py)
#   relax_more  the relaxations that stopped at 1000 steps, continued for up to 2000
#               more (4 array tasks, 8 at a time per GPU)
#   runs        O9P2Te2 (the missing composition), As2Se3 and B2O3 seeds 1-4, and
#               As2Se3 in 120/240/480-atom cells (seeds 0-1), 8 at a time
# Also prints what the DFT follow-up jobs would need (VASP access, scheduler).
set -u
ROOT=${AMORPH_ROOT:-/data/kchoudh2/work/amorph}
UDATA=${UDATA:-/data/$USER}
PY=${AFF_PY:-$UDATA/miniforge3-aarch64/envs/alignn/bin/python}   # aarch64, for the GB10 nodes
ALIGNN=${AFF_ALIGNN:-$UDATA/ffmax/alignn_6a20fb5}
MODEL=${AFF_MODEL:-$UDATA/ffmax/models/alignn_ff_matpes_pbe}
MODEL_MD5=270101246e55aae9d75554ad1dbbe973   # = the copy on the Mac and in your models.md5
AFFMQ_MD5=dd71488f946daeefbf76d2e740855f55   # aff_mq.py as committed in the manuscript repo
HERE=$(cd "$(dirname "$0")" && pwd)
W=~/amorph_jobs/aff
fail=0
ok() { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }
md5() { md5sum "$1" 2>/dev/null | cut -d' ' -f1; }

echo "=== checks"
[ -x "$PY" ] && ok "python $PY" || bad "no python at $PY"
if [ -d "$ALIGNN/alignn/ff" ]; then
  ok "alignn source $ALIGNN"
  # aff_mq.py does: from alignn.ff.ff import AlignnAtomwiseCalculator, then
  # AlignnAtomwiseCalculator(path=, model_filename=, stress_wt=1, device=)
  CS=$(grep -l '^class AlignnAtomwiseCalculator' "$ALIGNN"/alignn/ff/*.py 2>/dev/null | head -1)
  if [ -n "$CS" ]; then
    sig=$(awk '/^class AlignnAtomwiseCalculator/{c=1} c&&/def __init__\(/{s=1} s{print} s&&/^[[:space:]]*\):/{exit}' "$CS")
    miss=""
    for arg in path model_filename stress_wt device; do
      echo "$sig" | grep -qw "$arg" || miss="$miss $arg"
    done
    [ -z "$miss" ] && ok "AlignnAtomwiseCalculator ($(basename "$CS")) takes path, model_filename, stress_wt, device" \
      || bad "AlignnAtomwiseCalculator in $CS lacks:$miss (aff_mq.py passes them)"
    grep -q AlignnAtomwiseCalculator "$ALIGNN/alignn/ff/ff.py" \
      && ok "alignn.ff.ff provides AlignnAtomwiseCalculator" \
      || bad "alignn/ff/ff.py does not provide AlignnAtomwiseCalculator (aff_mq.py imports it from there)"
  else
    bad "no AlignnAtomwiseCalculator class in $ALIGNN/alignn/ff"
  fi
  [ -r "$ALIGNN/alignn/models/alignn_atomwise_pure.py" ] && ok "alignn_atomwise_pure model class present" \
    || bad "no alignn/models/alignn_atomwise_pure.py (the MatPES-PBE config needs it)"
else
  bad "no alignn/ff in $ALIGNN"
fi
if [ -r "$MODEL/best_model.pt" ] && [ -r "$MODEL/config.json" ]; then
  [ "$(md5 "$MODEL/best_model.pt")" = "$MODEL_MD5" ] && ok "model $MODEL (md5 matches)" \
    || bad "model md5 $(md5 "$MODEL/best_model.pt") is not $MODEL_MD5"
else
  bad "no best_model.pt/config.json in $MODEL"
fi
for f in aff_mq.py aff_relax_more.py aff_check_model.py; do
  [ -r "$HERE/$f" ] || bad "missing $HERE/$f (scp it next to this script)"
done
[ -r "$ROOT/alignn_ff_sciglass/sciglass.jsonl" ] || bad "cannot read $ROOT/alignn_ff_sciglass/sciglass.jsonl"
k=$(md5 "$ROOT/alignn_ff_sciglass/aff_mq.py")
[ "$k" = "$AFFMQ_MD5" ] && ok "Kamal's aff_mq.py is the repo version" \
  || echo "note  Kamal's aff_mq.py (md5 $k) differs from the repo version"
[ $fail = 0 ] || { echo "stopping: nothing was prepared"; exit 1; }

mkdir -p "$W/logs" "$W/check" "$W/relax_more" "$W/runs"
cp "$HERE/aff_mq.py" "$HERE/aff_relax_more.py" "$HERE/aff_check_model.py" "$W/"
cp "$ROOT/alignn_ff_sciglass/sciglass.jsonl" "$W/"
cat > "$W/config.sh" <<EOF
ROOT=$ROOT
PY=$PY
MODEL=$MODEL
export PYTHONPATH=$ALIGNN OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF

# relaxations that stopped at the step limit
grep -l '"relax_converged": false' "$ROOT"/alignn_ff_sciglass/matpes_pbe/*_s0/result.json \
  | xargs -r -n1 dirname > "$W/relax_more.list"

# melt-quench runs: <task index> <seed> <dims or ->; largest first
idx() { grep -n "\"id\": \"$1\"" "$W/sciglass.jsonl" | head -1 | cut -d: -f1 | awk '{print $1-1}'; }
AS=$(idx As2Se3_JVASP-151354); BO=$(idx B2O3_JVASP-152827); OP=$(idx O9P2Te2_JVASP-137249)
for v in AS BO OP; do [ -n "${!v}" ] || { echo "FAIL  task index for $v not found"; exit 1; }; done
{
  for s in 0 1; do echo "$AS $s 2,6,2"; done     # 480 atoms (27 x 23 x 19 A)
  for s in 0 1; do echo "$AS $s 1,6,2"; done     # 240 atoms
  for s in 0 1; do echo "$AS $s 1,3,2"; done     # 120 atoms
  echo "$OP 0 -"
  for s in 1 2 3 4; do echo "$AS $s -"; echo "$BO $s -"; done   # standard 60-atom cells
} > "$W/runs.list"

cat > "$W/relax_one.sh" <<'EOF'
#!/bin/bash
# relax_one.sh <source run folder>
. ./config.sh
id=$(basename "$1")
$PY aff_relax_more.py --src "$1" --model "$MODEL" --outdir relax_more --steps 2000 \
  --device cuda > "logs/relax_$id.log" 2>&1
echo "$(date +%F_%T) $id rc=$?" >> logs/relax_more_progress.txt
EOF
cat > "$W/run_one.sh" <<'EOF'
#!/bin/bash
# run_one.sh <task index> <seed> <dims or ->
. ./config.sh
extra=""; [ "$3" != "-" ] && extra="--dims $3 --max-atoms 1000"
$PY aff_mq.py --tasks sciglass.jsonl --index "$1" --seed "$2" --model "$MODEL" \
  --outdir runs --device cuda $extra > "logs/run_$1_s$2_${3//,/x}.log" 2>&1
echo "$(date +%F_%T) $1 $2 $3 rc=$?" >> logs/runs_progress.txt
EOF
chmod +x "$W/relax_one.sh" "$W/run_one.sh"

HDR='#SBATCH -p gpu
#SBATCH --exclude=atomgptlab03
#SBATCH -N 1
#SBATCH --gres=gpu:1'
cat > "$W/check.sbatch" <<EOF
#!/bin/bash
$HDR
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J aff_check
#SBATCH -o logs/check-%j.out
cd "\$SLURM_SUBMIT_DIR"; . ./config.sh
echo "\$(hostname) \$(date)"
\$PY aff_check_model.py "\$ROOT" "\$MODEL" check/energies.csv --device cuda
EOF
cat > "$W/relax_more.sbatch" <<EOF
#!/bin/bash
$HDR
#SBATCH -c 20
#SBATCH --mem=0
#SBATCH -t 12:00:00
#SBATCH --array=0-3
#SBATCH -J aff_relax
#SBATCH -o logs/relax_more-%A_%a.out
cd "\$SLURM_SUBMIT_DIR"
echo "\$(hostname) \$(date)"
awk -v k=\$SLURM_ARRAY_TASK_ID 'NR % 4 == k' relax_more.list | xargs -P 8 -n 1 ./relax_one.sh
echo "done \$(date)"
EOF
cat > "$W/runs.sbatch" <<EOF
#!/bin/bash
$HDR
#SBATCH -c 20
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH -J aff_runs
#SBATCH -o logs/runs-%j.out
cd "\$SLURM_SUBMIT_DIR"
echo "\$(hostname) \$(date)"
xargs -P 8 -L 1 ./run_one.sh < runs.list
echo "done \$(date)"
EOF
cat > "$W/submit.sh" <<'EOF'
#!/bin/bash
cd ~/amorph_jobs/aff || exit 1
c=$(sbatch --parsable check.sbatch) || exit 1
r=$(sbatch --parsable --dependency=afterok:$c relax_more.sbatch) || exit 1
u=$(sbatch --parsable --dependency=afterok:$c runs.sbatch) || exit 1
echo "submitted: check $c; relax_more $r and runs $u start only if the check passes"
echo "status: squeue -u $USER    check result: tail ~/amorph_jobs/aff/logs/check-$c.out"
EOF
cat > "$W/collect.sh" <<'EOF'
#!/bin/bash
# Bundle the results (small: POSCARs, logs, json) to copy back.
cd ~/amorph_jobs || exit 1
tar czf ~/amorph_aff_results.tgz aff/check aff/relax_more aff/runs aff/logs aff/runs.list aff/relax_more.list
ls -la ~/amorph_aff_results.tgz
EOF
chmod +x "$W/submit.sh" "$W/collect.sh"

echo
echo "=== prepared in $W"
echo "relax_more: $(wc -l < "$W/relax_more.list") relaxations to continue"
echo "runs: $(wc -l < "$W/runs.list") melt-quenches (index seed dims):"
sed 's/^/  /' "$W/runs.list" | tr '\n' ';'; echo
echo "submit with: bash ~/amorph_jobs/aff/submit.sh"

echo
echo "=== for the DFT jobs (not prepared yet)"
for f in /opt/vasp/bin/vasp_gam \
         /data/kchoudh2/Software/vasp.6.5.1_gpu_gb10_omp/bin/vasp_std \
         /data/kchoudh2/Software/nvhpc/install/Linux_aarch64/25.11/compilers/bin/nvc \
         /data/kchoudh2/work/JARVIS-DFTplus/vdw_kernel.bindat; do
  if [ -x "$f" ] || { [ -r "$f" ] && [ "${f##*.}" = bindat ]; }; then echo "usable     $f"
  elif [ -e "$f" ]; then echo "no access  $f"
  else echo "not found  $f"; fi
done
scontrol show config 2>/dev/null | grep -iE '^(SchedulerType|PriorityType|PriorityWeight[a-z]*|PriorityDecayHalfLife|PreemptType) '
CPUN=$(sinfo -h -N -p cpu -o %N 2>/dev/null | sort -u | tr '\n' ' ')
GPUN=$(sinfo -h -N -p gpu -o %N 2>/dev/null | sort -u | tr '\n' ' ')
echo "cpu nodes: $CPUN"
echo "gpu nodes: $GPUN"
echo "Kamal's DFT runs whose MD ran on a GPU node (natoms, MD and relax wall seconds):"
for s in "$ROOT"/sciglass/runs/*/slurm-*.out; do
  h=$(awk '/^MD start/{print $3; exit}' "$s" 2>/dev/null)
  [ -n "$h" ] || continue
  case " $GPUN " in *" $h "*) ;; *) continue ;; esac
  d=$(dirname "$s")
  n=$(grep -o '"natoms": *[0-9]*' "$d/meta.json" 2>/dev/null | grep -o '[0-9]*$')
  echo "  $(basename "$d") host=$h natoms=$n md_s=$(cut -d' ' -f2 "$d/wall_time.txt" 2>/dev/null) relax_s=$(cut -d' ' -f2 "$d/relax/wall_time.txt" 2>/dev/null)"
done | head -15
