#!/bin/bash
# Collect what the local analysis needs from the AmorphMat run folder, read-only.
#
# Writes only $OUT (default ~/amorph_check) and $BUNDLE (default ~/amorph_bundle.tgz):
#   status.txt          run counts, unreadable files, queue, GeO2 / O9P2Te2 runs,
#                       ALIGNN-FF folders without a relaxed structure, model/setting folders
#   capped_volumes.txt  DFT relaxations that hit the 300-step limit: cell volume at the
#                       start, 20 steps before the end, and at the end (from OUTCAR)
#   relaxed_runs.txt    finished DFT relaxations: MD start temperature (TEBEG; 6000 =
#                       the paper's protocol, 4000 = v2) and relaxation steps
#   tables/             dft_tables.py output (refreshed sciglass_dft.csv with Tg,
#                       sciglass_stats.json, tab_*.tex) and sciglass_tg_records.csv
#                       (every SciGlass Tg record behind the Tg column, checked against it)
#   files.txt           list of the small files packed into the bundle
#   unreadable.txt      files left out because this user cannot read them
# The bundle holds structures (POSCAR, CONTCAR, POSCAR_relaxed), meta.json, OSZICAR,
# wall_time.txt, ALIGNN-FF result.json and job scripts; no OUTCARs, no database glasses.
#
# usage (on the cluster):  bash cluster_collect.sh [run root]
#   run root defaults to $AMORPH_ROOT, then /data/kchoudh2/work/amorph
# Copy dft_tables.py and sciglass_tg_records.py (scripts/) next to this script. A
# dft_tables.py in the run root is used instead if there is one. dft_tables.py reads
# sciglass/, dft-md/ and npt_test/ next to itself, so the repo copy runs from a
# temporary folder of links to the run root; nothing is written in the run root.

ROOT="${1:-${AMORPH_ROOT:-/data/kchoudh2/work/amorph}}"
OUT="${OUT:-$HOME/amorph_check}"
BUNDLE="${BUNDLE:-$HOME/amorph_bundle.tgz}"
M="alignn_ff_sciglass alignn_ff_mptrj alignn_ff_matpes_pbe alignn_ff_matpes_r2scan alignn_ff_v12_dft3d"
HERE=$(cd "$(dirname "$0")" && pwd)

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
  echo "--- SciGlass data (sciglass/data)"
  ls -la sciglass/data 2>&1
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

# ---- protocol of each finished DFT relaxation ----------------------------
for d in sciglass/runs/*/; do
  [ -f "$d/relax/wall_time.txt" ] || continue
  t=$(awk -F= '/^[[:space:]]*TEBEG/{v=$2; gsub(/[[:space:]]/, "", v); match(v, /^[0-9.]+/); print substr(v, RSTART, RLENGTH); exit}' "$d/INCAR" 2>/dev/null)
  echo "$(basename "$d") TEBEG=${t:-?} relax_steps=$(grep -c "F=" "$d/relax/OSZICAR" 2>/dev/null)"
done > "$OUT/relaxed_runs.txt"

# ---- refresh the DFT density tables and the SciGlass Tg records ----------
# (standard library only; see the usage note above)
TAB="" SH=""
if [ -f dft_tables.py ]; then
  TAB="$ROOT/dft_tables.py"
elif [ -f "$HERE/dft_tables.py" ]; then
  SH=$(mktemp -d "${TMPDIR:-/tmp}/amorph_root.XXXXXX") || exit 1
  for x in sciglass dft-md npt_test; do ln -s "$ROOT/$x" "$SH/$x"; done
  cp "$HERE/dft_tables.py" "$SH/dft_tables.py"
  TAB="$SH/dft_tables.py"
fi
if [ -n "$TAB" ]; then
  echo "using $TAB" > "$OUT/dft_tables.log"
  python3 "$TAB" "$OUT/tables" >> "$OUT/dft_tables.log" 2>&1 \
    || echo "dft_tables.py failed, see $OUT/dft_tables.log"
else
  echo "no dft_tables.py in $ROOT or $HERE: DFT tables and Tg not refreshed" | tee "$OUT/dft_tables.log"
fi
if [ -n "$SH" ]; then  # remove the links and the copy only (rm -f does not follow links)
  rm -f "$SH/sciglass" "$SH/dft-md" "$SH/npt_test" "$SH/dft_tables.py"
  rmdir "$SH"
fi
if [ -f "$HERE/sciglass_tg_records.py" ]; then
  chk=""; [ -s "$OUT/tables/sciglass_dft.csv" ] && chk="$OUT/tables/sciglass_dft.csv"
  python3 "$HERE/sciglass_tg_records.py" sciglass/data "$OUT/tables/sciglass_tg_records.csv" $chk \
    > "$OUT/tg_records.log" 2>&1 || echo "sciglass_tg_records.py failed or found mismatches, see $OUT/tg_records.log"
else
  echo "no $HERE/sciglass_tg_records.py: Tg records not exported" | tee "$OUT/tg_records.log"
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
} 2>/dev/null > "$OUT/files_all.txt"
# skip files this user cannot read (for example, one a running job has just written)
while IFS= read -r f; do
  if [ -r "$f" ]; then echo "$f"; else echo "$f" >&3; fi
done < "$OUT/files_all.txt" > "$OUT/files.txt" 3> "$OUT/unreadable.txt"
rm -f "$OUT/files_all.txt"

T="${BUNDLE%.tgz}.tar"
IGN=""; tar --version 2>/dev/null | grep -q GNU && IGN="--ignore-failed-read"  # in case one changes meanwhile
tar cf "$T" $IGN -T "$OUT/files.txt" || exit 1                  # run files, relative to ROOT
tar rf "$T" -C "$(dirname "$OUT")" "$(basename "$OUT")" || exit 1  # append the check outputs
gzip -c "$T" > "$BUNDLE" && rm -f "$T" || exit 1
echo "== bundle: $BUNDLE ($(du -h "$BUNDLE" | cut -f1), $(wc -l < "$OUT/files.txt") files);" \
     "capped relaxations: $(wc -l < "$OUT/capped_volumes.txt")"
echo "== finished DFT relaxations by MD start temperature:" \
     "$(awk '{print $2}' "$OUT/relaxed_runs.txt" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
echo "== tables: $(ls "$OUT/tables" 2>/dev/null | tr '\n' ' ')"
echo "== unreadable files skipped: $(wc -l < "$OUT/unreadable.txt" | tr -d ' ')"
sed 's/^/   /' "$OUT/unreadable.txt"
tail -n 3 "$OUT/dft_tables.log" "$OUT/tg_records.log" 2>/dev/null
cat "$OUT/status.txt"
