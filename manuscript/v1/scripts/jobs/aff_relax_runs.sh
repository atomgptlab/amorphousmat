#!/bin/bash
# Prepare, on the atomgptlab login node and as your own user, the continuation of the
# extra ALIGNN-FF melt-quench relaxations (the "runs" job from aff_followup.sh:
# O9P2Te2, As2Se3/B2O3 seeds 1-4, As2Se3 in 120/240/480-atom cells) that stopped at
# the 1000-step limit. Same treatment as relax_more: aff_relax_more.py with the
# MatPES-PBE model, up to 2000 more FIRE steps. Nothing is submitted.
#
# Uses ~/amorph_jobs/aff as set up by aff_followup.sh (config.sh, aff_relax_more.py,
# runs/) and writes there: relax_runs.list, relax_runs_one.sh, relax_runs.sbatch,
# relax_runs/; also adds relax_runs to collect.sh.
#
#   bash aff_relax_runs.sh        then, to submit:   sbatch ~/amorph_jobs/aff/relax_runs.sbatch
#
# aff_relax_more.py names its output folder after the glass without _s<seed>, so each
# run gets its own --outdir (relax_runs/<run folder name>/) and seeds do not collide.
set -u
W=${AFF_W:-$HOME/amorph_jobs/aff}
RELAX_MORE_MD5=${RELAX_MORE_MD5:-ccff3ecac58076b394b907a548d68652}  # repo aff_relax_more.py (what relax_more runs)
MODEL_MD5=${MODEL_MD5:-270101246e55aae9d75554ad1dbbe973}            # MatPES-PBE best_model.pt
fail=0
ok() { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }
md5() { md5sum "$1" 2>/dev/null | cut -d' ' -f1; }

echo "=== checks"
cd "$W" 2>/dev/null || { echo "FAIL  no $W (aff_followup.sh sets it up)"; exit 1; }
if [ -r config.sh ]; then
  . ./config.sh
  ok "config.sh"
else
  bad "no $W/config.sh"
fi
[ -x "${PY:-}" ] && ok "python $PY" || bad "no python at ${PY:-(unset)}"
[ "$(md5 aff_relax_more.py)" = "$RELAX_MORE_MD5" ] && ok "aff_relax_more.py is the repo version (the one relax_more uses)" \
  || bad "aff_relax_more.py md5 $(md5 aff_relax_more.py) is not $RELAX_MORE_MD5"
[ "$(md5 "${MODEL:-}/best_model.pt")" = "$MODEL_MD5" ] && ok "model ${MODEL:-} (md5 matches)" \
  || bad "model md5 differs or missing: ${MODEL:-(unset)}/best_model.pt"
ls runs/*/result.json > /dev/null 2>&1 && ok "runs/ has results" || bad "no runs/*/result.json in $W"
grep -q 'aff/relax_more.list' collect.sh 2>/dev/null && ok "collect.sh (from aff_followup.sh)" || bad "collect.sh missing or not the aff_followup.sh version"
[ $fail = 0 ] || { echo "stopping: nothing was prepared"; exit 1; }

# finished runs whose relaxation hit the step limit, largest cell first
for f in runs/*/result.json; do
  grep -q '"status": "done"' "$f" && grep -q '"relax_converged": false' "$f" || continue
  n=$(grep -o '"natoms": [0-9]*' "$f" | grep -o '[0-9]*$')
  echo "$n $(cd "$(dirname "$f")" && pwd)"
done | sort -k1,1nr | cut -d' ' -f2 > relax_runs.list
[ -s relax_runs.list ] || { echo "FAIL  no unconverged runs found; nothing was prepared"; exit 1; }
mkdir -p relax_runs logs

cat > relax_runs_one.sh <<'EOF'
#!/bin/bash
# relax_runs_one.sh <run folder>
. ./config.sh
r=$(basename "$1")
$PY aff_relax_more.py --src "$1" --model "$MODEL" --outdir "relax_runs/$r" --steps 2000 \
  --device cuda > "logs/relax_runs_$r.log" 2>&1
echo "$(date +%F_%T) $r rc=$?" >> logs/relax_runs_progress.txt
EOF
chmod +x relax_runs_one.sh

cat > relax_runs.sbatch <<EOF
#!/bin/bash
#SBATCH -p gpu
#SBATCH --exclude=atomgptlab03
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH --mem=0
#SBATCH -t 08:00:00
#SBATCH -J aff_rruns
#SBATCH -o $W/logs/relax_runs-%j.out
cd "$W" || exit 1
echo "\$(hostname) \$(date)"
xargs -P 8 -n 1 ./relax_runs_one.sh < relax_runs.list
echo "done \$(date)"
EOF

if ! grep -q 'aff/relax_runs ' collect.sh; then
  sed -i.bak 's#aff/relax_more.list$#aff/relax_more.list aff/relax_runs aff/relax_runs.list#' collect.sh
fi
grep -q 'aff/relax_runs aff/relax_runs.list' collect.sh && ok "collect.sh now also bundles relax_runs" \
  || echo "FAIL  could not add relax_runs to collect.sh (bundle by hand)"

echo
echo "=== prepared in $W"
echo "relax_runs: $(wc -l < relax_runs.list | tr -d ' ') relaxations to continue (expected 13: 12 seed/size runs + O9P2Te2):"
sed "s#^.*/#  #" relax_runs.list
echo "submit with: sbatch $W/relax_runs.sbatch"
echo "status: squeue -u \$USER; tail -n 2 $W/logs/relax_runs_progress.txt 2>/dev/null"
