#!/bin/bash
# Prepare, on the atomgptlab login node and as your own user, a test of whether the
# hard 3.5 A three-body cutoff stops the ALIGNN-FF glass relaxations from converging.
# Nothing is submitted. Reads the run root only; writes ~/amorph_jobs/smooth/.
# Copy aff_relax_more.py and aff_cutoff_diag.py next to this script first.
#
#   bash aff_smooth_test.sh            then, to submit:   bash ~/amorph_jobs/smooth/submit.sh
#
# Jobs (gpu partition, one GB10 each, independent of each other):
#   diag          forces of the 351 published MatPES-PBE glasses with the paper's
#                 model: are the largest forces on atoms with a pair at 3.5 A?
#   relax_hard    the 144 unconverged glasses and ~40 converged controls, relaxed
#                 from the published structures with AFF-r2SCAN (matpes_r2scan_paper)
#   relax_smooth  the same with aff_smooth (AFF-r2SCAN retrained with smooth_messages,
#                 same data and settings), same code (alignn_smooth), same FIRE settings
set -u
ROOT=${AMORPH_ROOT:-/data/kchoudh2/work/amorph}
UDATA=${UDATA:-/data/$USER}
B=${FFMAX:-$UDATA/ffmax}
PY=${AFF_PY:-$UDATA/miniforge3-aarch64/envs/alignn/bin/python}
ALIGNN=$B/alignn_6a20fb5          # unpatched; the paper's MatPES-PBE code path
ALIGNN_SMOOTH=$B/alignn_smooth    # patched (smooth_messages); runs both r2SCAN models
PBE=$B/models/alignn_ff_matpes_pbe
HARD=$B/models/matpes_r2scan_paper
SMOOTH=$B/models/aff_smooth
PBE_MD5=270101246e55aae9d75554ad1dbbe973
HARD_MD5=92cfe2955622c198c03085fc5320296b
HERE=$(cd "$(dirname "$0")" && pwd)
W=~/amorph_jobs/smooth
fail=0
ok() { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }
md5() { md5sum "$1" 2>/dev/null | cut -d' ' -f1; }
cfg() {  # cfg <model dir> <key>: value from the model block, else top level
  python3 - "$1/config.json" "$2" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); k = sys.argv[2]
v = c.get("model", {}).get(k)
print(c.get(k) if v is None else v)
EOF
}

echo "=== checks"
[ -x "$PY" ] && ok "python $PY" || bad "no python at $PY"
for f in aff_relax_more.py aff_cutoff_diag.py; do
  [ -r "$HERE/$f" ] || bad "missing $HERE/$f (scp it next to this script)"
done
[ -d "$ALIGNN/alignn/ff" ] && ok "alignn (unpatched) $ALIGNN" || bad "no alignn/ff in $ALIGNN"
if [ -d "$ALIGNN_SMOOTH/alignn/ff" ]; then
  ok "alignn (patched) $ALIGNN_SMOOTH"
  grep -q smooth_messages "$ALIGNN_SMOOTH"/alignn/models/alignn_atomwise_pure.py 2>/dev/null \
    && ok "patched alignn has smooth_messages" || bad "no smooth_messages in $ALIGNN_SMOOTH models"
  CS=$(grep -l '^class AlignnAtomwiseCalculator' "$ALIGNN_SMOOTH"/alignn/ff/*.py 2>/dev/null | head -1)
  sig=$(awk '/^class AlignnAtomwiseCalculator/{c=1} c&&/def __init__\(/{s=1} s{print} s&&/^[[:space:]]*\):/{exit}' "$CS" 2>/dev/null)
  miss=""
  for arg in path model_filename stress_wt device; do echo "$sig" | grep -qw "$arg" || miss="$miss $arg"; done
  [ -n "$CS" ] && [ -z "$miss" ] && grep -q AlignnAtomwiseCalculator "$ALIGNN_SMOOTH/alignn/ff/ff.py" \
    && ok "patched AlignnAtomwiseCalculator takes the arguments aff_relax_more.py passes" \
    || bad "patched AlignnAtomwiseCalculator: missing${miss:- class or ff.py export}"
else
  bad "no alignn/ff in $ALIGNN_SMOOTH"
fi
[ "$(md5 "$PBE/best_model.pt")" = "$PBE_MD5" ] && ok "MatPES-PBE weights (md5)" || bad "MatPES-PBE md5 differs or missing: $PBE"
[ "$(md5 "$HARD/best_model.pt")" = "$HARD_MD5" ] && ok "AFF-r2SCAN weights (md5)" || bad "AFF-r2SCAN md5 differs or missing: $HARD"
if [ -r "$SMOOTH/model.md5" ]; then
  (cd "$SMOOTH" && md5sum -c --quiet model.md5) && ok "aff_smooth matches its model.md5" || bad "aff_smooth differs from its model.md5"
else
  bad "no $SMOOTH/model.md5"
fi
if [ $fail = 0 ]; then
  for k in smooth_messages three_body_cutoff cutoff max_neighbors; do
    h=$(cfg "$HARD" $k); s=$(cfg "$SMOOTH" $k)
    echo "      $k: hard=$h smooth=$s"
  done
  [ "$(cfg "$SMOOTH" smooth_messages)" = True ] || bad "aff_smooth config does not switch smooth_messages on"
  [ "$(cfg "$HARD" smooth_messages)" != True ] || bad "matpes_r2scan_paper config has smooth_messages on"
  [ "$(cfg "$HARD" three_body_cutoff)" = "$(cfg "$SMOOTH" three_body_cutoff)" ] \
    && [ "$(cfg "$HARD" cutoff)" = "$(cfg "$SMOOTH" cutoff)" ] \
    && ok "same cutoffs in both r2SCAN models" || bad "the two r2SCAN models have different cutoffs"
fi
[ $fail = 0 ] || { echo "stopping: nothing was prepared"; exit 1; }

mkdir -p "$W/logs" "$W/diag" "$W/relax_hard" "$W/relax_smooth"
cp "$HERE/aff_relax_more.py" "$HERE/aff_cutoff_diag.py" "$W/"
cat > "$W/config.sh" <<EOF
PY=$PY
ALIGNN=$ALIGNN
PBE=$PBE
HARD=$HARD
SMOOTH=$SMOOTH
export PYTHONPATH=$ALIGNN_SMOOTH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
A="$ROOT/alignn_ff_sciglass/matpes_pbe"
ls -d "$A"/*_s0 | while read -r d; do [ -s "$d/POSCAR_relaxed" ] && echo "$d"; done > "$W/all.list"
grep -l '"relax_converged": false' "$A"/*_s0/result.json | xargs -r -n1 dirname > "$W/unconverged.list"
grep -l '"relax_converged": true' "$A"/*_s0/result.json | xargs -r -n1 dirname | sort | awk 'NR % 5 == 1' > "$W/controls.list"
cat "$W/unconverged.list" "$W/controls.list" > "$W/relax.list"

cat > "$W/relax_one.sh" <<'EOF'
#!/bin/bash
# relax_one.sh <hard|smooth> <published run folder>
. ./config.sh
case "$1" in hard) M=$HARD ;; smooth) M=$SMOOTH ;; *) echo "hard or smooth"; exit 2 ;; esac
id=$(basename "$2")
$PY aff_relax_more.py --src "$2" --model "$M" --outdir "relax_$1" --steps 2000 \
  --device cuda > "logs/relax_$1_$id.log" 2>&1
echo "$(date +%F_%T) $1 $id rc=$?" >> "logs/relax_$1_progress.txt"
EOF
chmod +x "$W/relax_one.sh"

HDR='#SBATCH -p gpu
#SBATCH --exclude=atomgptlab03
#SBATCH -N 1
#SBATCH --gres=gpu:1'
cat > "$W/diag.sbatch" <<EOF
#!/bin/bash
$HDR
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J aff_diag
#SBATCH -o logs/diag-%j.out
cd "\$SLURM_SUBMIT_DIR"; . ./config.sh
export PYTHONPATH=\$ALIGNN   # the paper's model with the paper's code
echo "\$(hostname) \$(date)"
\$PY aff_cutoff_diag.py --model "\$PBE" --out diag/pbe_published.csv --device cuda \$(cat all.list)
EOF
for m in hard smooth; do
cat > "$W/relax_$m.sbatch" <<EOF
#!/bin/bash
$HDR
#SBATCH -c 20
#SBATCH --mem=0
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -J aff_$m
#SBATCH -o logs/relax_$m-%A_%a.out
cd "\$SLURM_SUBMIT_DIR"
echo "\$(hostname) \$(date)"
awk -v k=\$SLURM_ARRAY_TASK_ID 'NR % 3 == k' relax.list | xargs -P 8 -n 1 ./relax_one.sh $m
echo "done \$(date)"
EOF
done
cat > "$W/submit.sh" <<'EOF'
#!/bin/bash
cd ~/amorph_jobs/smooth || exit 1
d=$(sbatch --parsable diag.sbatch) || exit 1
h=$(sbatch --parsable relax_hard.sbatch) || exit 1
s=$(sbatch --parsable relax_smooth.sbatch) || exit 1
echo "submitted: diag $d, relax_hard $h (array 0-2), relax_smooth $s (array 0-2)"
echo "status: squeue -u $USER; tail -n 2 ~/amorph_jobs/smooth/logs/*progress.txt 2>/dev/null"
EOF
cat > "$W/collect.sh" <<'EOF'
#!/bin/bash
cd ~/amorph_jobs || exit 1
tar czf ~/amorph_smooth_results.tgz smooth/diag smooth/relax_hard smooth/relax_smooth smooth/logs smooth/*.list
ls -la ~/amorph_smooth_results.tgz
EOF
chmod +x "$W/submit.sh" "$W/collect.sh"

echo
echo "=== prepared in $W"
echo "diag: $(wc -l < "$W/all.list") published glasses"
echo "relax: $(wc -l < "$W/unconverged.list") unconverged + $(wc -l < "$W/controls.list") converged controls, with each r2SCAN model"
echo "submit with: bash ~/amorph_jobs/smooth/submit.sh"
