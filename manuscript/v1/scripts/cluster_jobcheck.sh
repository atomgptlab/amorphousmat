#!/bin/bash
# Read-only check, on the atomgptlab login node, of what is needed to run follow-up
# jobs (DFT relaxation restarts, an As2Se3 size test, ALIGNN-FF reruns) as your own user.
# Reads the run root; writes only ~/amorph_jobs/check.txt (and aff_relax_tail.txt).
#
#   bash cluster_jobcheck.sh [run root]     (default $AMORPH_ROOT, then
#                                            /data/kchoudh2/work/amorph)
ROOT=${1:-${AMORPH_ROOT:-/data/kchoudh2/work/amorph}}
OUT=~/amorph_jobs
UDATA=${UDATA:-/data/$USER}   # your own data folder on the cluster
mkdir -p "$OUT"
have() { command -v "$1" >/dev/null 2>&1; }
T=""; have timeout && T="timeout 30"
# the module command is a shell function that non-interactive shells may lack
if [ -z "$(type -t module)" ]; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    [ -r "$f" ] && . "$f" >/dev/null 2>&1 && break
  done
fi
# the step-capped DFT relaxations still changing volume at the 300-step cap
CAPPED="AsS3_JVASP-139736 As4Se3_JVASP-61044 AsS2_JVASP-139732 AsSe_JVASP-63490
CaO3Si_JVASP-164055 PSe_JVASP-5596 P2Se5_JVASP-5590 AsSe3_JVASP-137201"
SIZE=As2Se3_JVASP-151354

h() { printf '\n=== %s\n' "$*"; }

{
echo "user: $USER   host: $(hostname) ($(uname -m))   root: $ROOT   date: $(date)"

h "Slurm partitions (name, avail, time limit, nodes, GRES, CPUs/node, memory MB, features)"
if have sinfo; then
  $T sinfo -h -o '%P %a %l %D %G %c %m %f' | sort -u
  h "Your Slurm associations (account, partition, qos)"
  $T sacctmgr -nP show assoc user="$USER" format=account,partition,qos 2>&1 | head -20
  h "Queue"
  echo "your jobs: $($T squeue -h -u "$USER" | wc -l)"
  echo "kchoudh2 jobs: $($T squeue -h -u kchoudh2 | wc -l) total," \
       "$($T squeue -h -u kchoudh2 -t R | wc -l) running"
  $T squeue -h -u kchoudh2 -t R -o '%P %D %C %b' | sort | uniq -c | head
else
  echo "no sinfo on this node"
fi

h "Home disk"
df -h ~ 2>&1 | tail -1
have quota && $T quota -s 2>&1 | tail -3

h "VASP: your environment"
for v in VASP_GAM VASP_STD VASP_PP_PATH VDW_KERNEL VASP_GPU_CMD; do
  echo "$v=${!v:-<unset>}"
done
for c in vasp_gam vasp_std vasp_ncl mpirun srun; do
  printf '%-9s %s\n' "$c" "$(command -v $c || echo '-')"
done
if [ -n "$(type -t module)" ]; then
  echo "modules matching vasp/mpi/intel/cuda/conda:"
  ( module -t avail 2>&1 || true ) | grep -iE 'vasp|mpi|intel|oneapi|cuda|conda|python' | head -30
fi

h "Kamal's SciGlass job setup ($ROOT/sciglass)"
ls -la "$ROOT/sciglass" 2>&1 | head -20
for f in "$ROOT"/sciglass/*.sbatch "$ROOT"/sciglass/*.sh; do
  [ -r "$f" ] && { echo "--- $f"; grep -vE '^\s*$' "$f" | head -40; }
done

h "Size-test template run $SIZE"
R="$ROOT/sciglass/runs/$SIZE"
ls -la "$R" 2>&1 | head -30
echo "--- relax/"; ls -la "$R/relax" 2>&1 | head -20
for f in INCAR KPOINTS; do [ -r "$R/$f" ] && { echo "--- $f"; cat "$R/$f"; }; done
[ -r "$R/POTCAR" ] && { echo "--- POTCAR titles"; grep TITEL "$R/POTCAR"; }
[ -r "$R/vasp.out" ] && { echo "--- vasp.out head"; head -5 "$R/vasp.out"; }
for s in "$R"/slurm-*.out; do [ -r "$s" ] && { echo "--- $s"; head -5 "$s"; }; done

h "Capped DFT relaxations: inputs readable? (relax/{INCAR,POTCAR,KPOINTS,CONTCAR}, vdw kernel, steps)"
for id in $CAPPED; do
  R="$ROOT/sciglass/runs/$id"
  s=""
  for f in relax/INCAR relax/POTCAR relax/KPOINTS relax/CONTCAR vdw_kernel.bindat relax/vdw_kernel.bindat; do
    [ -r "$R/$f" ] && s="$s $f" || s="$s !$f"
  done
  n=$(grep -c 'F=' "$R/relax/OSZICAR" 2>/dev/null)
  echo "$id steps=${n:-?} :$s"
done
R="$ROOT/sciglass/runs/${CAPPED%% *}"
[ -r "$R/relax/INCAR" ] && { echo "--- ${CAPPED%% *} relax/INCAR"; cat "$R/relax/INCAR"; }

h "Kamal's DFT relaxations still in progress (wall_time.txt but no relax/wall_time.txt, as counted by cluster_collect.sh)"
for d in "$ROOT"/sciglass/runs/*/; do
  [ -f "$d/wall_time.txt" ] && [ ! -f "$d/relax/wall_time.txt" ] || continue
  n=$(grep -c 'F=' "$d/relax/OSZICAR" 2>/dev/null)
  m=no; [ -f "$d/md_done" ] && m=yes
  echo "$(basename "$d") md_done=$m relax_steps=${n:-0} last_modified=$(stat -c %y "$d/relax/OSZICAR" 2>/dev/null | cut -c1-16)"
done

h "ALIGNN-FF: tools and Python environments (an aarch64 env cannot run on an x86_64 login node: 'Exec format error')"
for c in python3 conda mamba apptainer singularity docker nvidia-smi; do
  printf '%-12s %s\n' "$c" "$(command -v $c || echo '-')"
done
PYS=""
have python3 && PYS="$(command -v python3)"
for base in ~/miniconda3 ~/anaconda3 ~/miniforge3 ~/mambaforge /opt/conda "$UDATA"/miniforge3*; do
  for p in "$base/bin/python" "$base"/envs/*/bin/python; do [ -x "$p" ] && PYS="$PYS $p"; done
done
if have conda; then
  for e in $(conda env list 2>/dev/null | awk '!/^#/ && NF {print $NF}'); do
    [ -x "$e/bin/python" ] && PYS="$PYS $e/bin/python"
  done
fi
for p in $(echo $PYS | tr ' ' '\n' | sort -u); do
  printf '%s: ' "$p"
  $T "$p" - <<'EOF' 2>&1 | tail -1
import importlib.util as u
mods = [m for m in ("alignn", "torch", "ase", "jarvis", "dgl") if u.find_spec(m)]
s = "has " + ",".join(mods) if mods else "none of alignn/torch/ase/jarvis/dgl"
if "alignn" in mods and u.find_spec("alignn.ff") is None:
    s += " (alignn without ff)"
print(s)
EOF
done

h "ALIGNN-FF model folders (best_model.pt) and containers"
for base in "$ROOT" "$(dirname "$ROOT")" ~ "$UDATA"; do
  $T find "$base" -maxdepth 4 \( -name best_model.pt -o -name '*.sif' \) 2>/dev/null
done | grep -v '/runs/' | sort -u | head -30 | while read -r f; do
  case "$f" in *matpes*) echo "$f  md5 $(md5sum "$f" 2>/dev/null | cut -d' ' -f1)" ;; *) echo "$f" ;; esac
done
for m in "$UDATA"/ffmax/models; do
  [ -d "$m" ] && { echo "--- $m"; ls "$m"; [ -r "$m/models.md5" ] && cat "$m/models.md5"; }
done
ls -la "$ROOT/alignn_ff_sciglass" 2>&1 | head -20

h "O9P2Te2 ALIGNN-FF failure (alignn_ff_sciglass, task index 171)"
tail -3 "$ROOT/alignn_ff_sciglass/logs/171.log" 2>&1
grep -h 'O9P2Te2\|^.* 171 rc' "$ROOT/alignn_ff_sciglass/progress.txt" 2>/dev/null | tail -3

h "ALIGNN-FF relaxations that stopped at 1000 steps: final fmax (eV/A) from relax.log"
: > "$OUT/aff_relax_tail.txt"
for f in $(grep -l '"relax_converged": false' "$ROOT"/alignn_ff_sciglass/matpes_pbe/*_s0/result.json 2>/dev/null); do
  d=$(dirname "$f")
  echo "$(basename "$d") $(tail -1 "$d/relax.log" 2>/dev/null)" >> "$OUT/aff_relax_tail.txt"
done
echo "runs: $(wc -l < "$OUT/aff_relax_tail.txt")  (per-run lines in $OUT/aff_relax_tail.txt)"
awk 'NF<3{m++; next} {f=$NF+0; if(f<0.1)a++; else if(f<0.2)b++; else if(f<0.5)c++; else d++}
     END{printf "final fmax <0.1: %d   0.1-0.2: %d   0.2-0.5: %d   >=0.5: %d   no relax.log: %d\n",a,b,c,d,m}' \
  "$OUT/aff_relax_tail.txt"
} 2>&1 | tee "$OUT/check.txt"
echo
echo "written: $OUT/check.txt"
