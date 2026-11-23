#!/bin/bash
# Post-quench DFT relaxation (ions + cell, ISIF=3) of each AIMD glass.
# Run from inside runs/<jid>/relax after the MD finished: copies ../CONTCAR.
set -e
[ -s ../CONTCAR ] || { echo "no ../CONTCAR"; exit 1; }
cp ../CONTCAR POSCAR; cp ../POTCAR ../KPOINTS .
E=$(awk -F= "/^ENCUT/{print \$2+0}" ../INCAR); E=$(python3 -c "print(int(round($E*1.3)))")
cat > INCAR <<EOI
PREC = Accurate
ENCUT = $E
GGA = BO
PARAM1 = 0.1833333333
PARAM2 = 0.22
LUSE_VDW = .TRUE.
AGGAC = 0.0
ISMEAR = 0
SIGMA = 0.05
IBRION = 2
ISIF = 3
NSW = 300
EDIFF = 1E-6
EDIFFG = -0.01
ISYM = 0
ALGO = Normal
LREAL = .FALSE.
NELM = 200
LCHARG = .FALSE.
LWAVE = .FALSE.
EOI
