#!/bin/bash
# Stage 3 (test): NPT Langevin MD (PSTRESS 0, ISIF 3) from the relaxed glass,
# then the same ISIF=3 relax as stage 2.  Usage:
#   setup_npt.sh <run_dir> <tag> <TEBEG> <TEEND> [NSW] [POTIM]
# creates <run_dir>/npt_<tag>/ (+ relax/ INCAR copied from <run_dir>/relax).
set -e
R=$(readlink -f $1); T=$2; TB=$3; TE=$4; NSW=${5:-3000}; POT=${6:-1.5}
D=$R/npt_$T; mkdir -p $D/relax; cd $D
cp $R/relax/CONTCAR POSCAR; cp $R/POTCAR $R/KPOINTS .
E=$(awk -F= '/^ENCUT/{print $2+0}' $R/INCAR)
EM=$(grep ENMAX POTCAR | awk '{gsub(";","");print $3}' | sort -g | tail -1)
E=$(python3 -c "print(int(round(max($E, 1.3*$EM))))")
NS=$(sed -n 7p POSCAR | wc -w)
G=$(python3 -c "print(' '.join(['10.0']*$NS))")
cat > INCAR <<EOI
PREC = Normal
ENCUT = $E
GGA = BO
PARAM1 = 0.1833333333
PARAM2 = 0.22
LUSE_VDW = .TRUE.
AGGAC = 0.0
ISMEAR = 0
SIGMA = 0.05
IBRION = 0
MDALGO = 3
ISIF = 3
PSTRESS = 0
LANGEVIN_GAMMA = $G
LANGEVIN_GAMMA_L = 10.0
PMASS = 100
ISYM = 0
TEBEG = $TB
TEEND = $TE
NSW = $NSW
POTIM = $POT
ALGO = Fast
LREAL = Auto
EDIFF = 1E-5
NELM = 200
LCHARG = .FALSE.
LWAVE = .FALSE.
EOI
echo $NSW > nsw_target
cp $R/relax/INCAR relax/INCAR; sed -i '/^NCORE/d' relax/INCAR
cp $R/POTCAR $R/KPOINTS relax/
cp ${VDW_KERNEL:-vdw_kernel.bindat} . ; cp vdw_kernel.bindat relax/
echo "$D ENCUT=$E T=$TB->$TE NSW=$NSW POTIM=$POT"
