#!/bin/bash
# Download the SciGlass tables used here (CSV conversion of the EPAM SciGlass
# release, https://github.com/epam/SciGlass, by drcassar/SciGlass).
# SciGlass: (c) EPAM Systems, Open Database License (ODbL) v1.0.
set -e
D=${1:-sciglass_data}
mkdir -p "$D"
U=https://raw.githubusercontent.com/drcassar/SciGlass/master/sciglass/select
for t in SciGK AtMol Gcomp GF ARHIV MolPc Reference Kod2Ref; do
  [ -s "$D/$t.csv.zip" ] || curl -sSL -o "$D/$t.csv.zip" "$U/$t.csv.zip"
done
curl -sSL -o "$D/LICENSE" https://raw.githubusercontent.com/epam/SciGlass/master/LICENSE
ls -la "$D"
