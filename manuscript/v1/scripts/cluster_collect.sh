#!/bin/bash
# Collect what the local analysis needs from the AmorphMat run folder, read-only.
#
# Writes only $OUT (default ~/amorph_check) and $BUNDLE (default ~/amorph_bundle.tgz):
#   status.txt          run counts, unreadable files, queue, GeO2 / O9P2Te2 runs,
#                       ALIGNN-FF folders without a relaxed structure, model/setting folders
#   capped_volumes.txt  DFT relaxations that hit the 300-step limit: cell volume at the
#                       start, 20 steps before the end, and at the end (from OUTCAR)
#   tables/             dft_tables.py output (refreshed sciglass_dft.csv, sciglass_stats.json)
#   files.txt           list of the small files packed into the bundle
# The bundle holds structures (POSCAR, CONTCAR, POSCAR_relaxed), meta.json, OSZICAR,
# wall_time.txt, ALIGNN-FF result.json and job scripts; no OUTCARs, no database glasses.
#
# usage (on the cluster):  bash cluster_collect.sh [run root]
#   run root defaults to $AMORPH_ROOT, then /data/kchoudh2/work/amorph

ROOT="${1:-${AMORPH_ROOT:-/data/kchoudh2/work/amorph}}"
OUT="${OUT:-$HOME/amorph_check}"
BUNDLE="${BUNDLE:-$HOME/amorph_bundle.tgz}"
M="alignn_ff_sciglass alignn_ff_mptrj alignn_ff_matpes_pbe alignn_ff_matpes_r2scan alignn_ff_v12_dft3d"

cd "$ROOT" || { echo "cannot enter $ROOT"; exit 1; }
mkdir -p "$OUT/tables" || exit 1
echo "collecting from $ROOT into $OUT ..."

# ---- status --------------------------------------------------------------
{
  echo "root: $ROOT   date: $(date)"
  echo "DFT run dirs:   $(ls -d sciglass/runs/*/ 2>/dev/null | wc -l)"
  echo "DFT MD done:    $(ls sciglass/runs/*/wall_time.txt 2>/dev/null | wc -l)"
  echo "DFT relax done: $(ls sciglass/runs/*/relax/wall_time.txt 2>/dev/null | wc -l)"
  echo "AFF dirs:       $(ls -d alignn_ff_sciglass/matpes_pbe/*/ 2>/dev/null | wc -l)"
  echo "AFF glasses:    $(ls alignn_ff_sciglass/matpes_pbe/*_s0/POSCAR_relaxed 2>/dev/null | wc -l)"
  echo "AFF dirs without POSCAR_relaxed:"
  for d in alignn_ff_sciglass/matpes_pbe/*/; do
    [ -f "$d/POSCAR_relaxed" ] || echo "  $d: $(ls "$d" | tr '\n' ' ')"
  done
  echo "unreadable CONTCAR/POSCAR_relaxed: $(find sciglass/runs alignn_ff_sciglass -maxdepth 4 \
    \( -name CONTCAR -o -name POSCAR_relaxed \) ! -readable 2>/dev/null | wc -l)"
  echo "kchoudh2 jobs queued: $(squeue -h -u kchoudh2 2>/dev/null | wc -l)"
  echo "--- GeO2 (JVASP-148914 vs 7992) and O9P2Te2 (JVASP-137249)"
  ls -d sciglass/runs/*_JVASP-{148914,7992,137249} \
        alignn_ff_sciglass/matpes_pbe/*_JVASP-{148914,7992,137249}_s0 2>&1
  grep -l 'JVASP-137249' alignn_ff_sciglass/*.jsonl alignn_ff_sciglass/*/*.jsonl 2>&1
  echo "--- model/setting folders"
  for m in $M; do ls -d "$m"/*/ 2>/dev/null; done
} > "$OUT/status.txt" 2>&1

# ---- relaxations that hit the 300-step cap -------------------------------
echo "checking step-capped relaxations (greps OUTCARs, takes a minute) ..."
for d in sciglass/runs/*/; do
  [ -f "$d/relax/wall_time.txt" ] || continue
  n=$(grep -c "F=" "$d/relax/OSZICAR" 2>/dev/null)
  [ "${n:-0}" -ge 300 ] || continue
  v=$(grep "volume of cell" "$d/relax/OUTCAR" 2>/dev/null | awk '{print $NF}')
  echo "$(basename "$d") steps=$n V0=$(echo "$v" | head -1)" \
       "V_end-20=$(echo "$v" | tail -21 | head -1) V_end=$(echo "$v" | tail -1)"
done > "$OUT/capped_volumes.txt"

# ---- refresh the DFT density tables (standard library only) --------------
if [ -f dft_tables.py ]; then
  python3 dft_tables.py "$OUT/tables" > "$OUT/dft_tables.log" 2>&1 \
    || echo "dft_tables.py failed, see $OUT/dft_tables.log"
fi

# ---- bundle the small files -----------------------------------------------
{
  find sciglass/runs -maxdepth 2 \( -name meta.json -o -name POSCAR -o -name wall_time.txt \)
  find sciglass/runs -mindepth 3 -maxdepth 3 -path '*/relax/*' \
       \( -name CONTCAR -o -name OSZICAR -o -name wall_time.txt \)
  find dft-md/runs/JVASP-{1002,8118,39,41,1174,1195} \
       \( -name POSCAR -o -name CONTCAR -o -name wall_time.txt \)
  ls npt_test/B2O3_npt.json dft_tables.py
  find $M -maxdepth 3 \( -name POSCAR_relaxed -o -name result.json \)
  find $M -maxdepth 2 \( -name '*.sbatch' -o -name '*.sh' -o -name '*.jsonl' \)
} 2>/dev/null > "$OUT/files.txt"

T="${BUNDLE%.tgz}.tar"
tar cf "$T" -T "$OUT/files.txt" || exit 1                       # run files, relative to ROOT
tar rf "$T" -C "$(dirname "$OUT")" "$(basename "$OUT")" || exit 1  # append the check outputs
gzip -c "$T" > "$BUNDLE" && rm -f "$T" || exit 1
echo "== bundle: $BUNDLE ($(ls -lh "$BUNDLE" | awk '{print $5}'), $(wc -l < "$OUT/files.txt") files);" \
     "capped relaxations: $(wc -l < "$OUT/capped_volumes.txt")"
cat "$OUT/status.txt"
