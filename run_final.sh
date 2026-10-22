#!/bin/bash
# Item 8: rerun everything with the final model.  usage: run_final.sh "<full model>" <tag> "<reduced model>"
set -x
F="$1"; T="$2"; RED="$3"
export SEEDS=0 NTHREADS=1
cd /home/claude/oect/run
# fits on all D1 (transfer shape) -> D2 (fine-tune and scratch), D2 + small-signal loss, D3, D4
MAIN_MODEL="$F" TR_WEIGHT=1 python3 stages.py interp_${T}T > out/interp_${T}T.log 2>&1
MAIN_MODEL="$F" INTERP_SUB=interp_${T}T JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2_${T} > out/d2_${T}.log 2>&1
AC_WEIGHT=1 MAIN_MODEL="$F" INTERP_SUB=interp_${T}T JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2ac_${T} > out/d2ac_${T}.log 2>&1
EPOCHS=400 P3_NAMES="$F" python3 stages.py p3rate_${T} > out/p3rate_${T}.log 2>&1
EPOCHS=400 P3_NAMES="$F" python3 stages.py p3vd_${T} > out/p3vd_${T}.log 2>&1
EPOCHS_D4=200 JOBS="M=$F" python3 stages.py d4_${T} > out/d4_${T}.log 2>&1
# robustness: multi-start, pre-step gate level
python3 multistart.py "$F" ${T} > out/ms_${T}.log 2>&1
VG0=-0.1 ONLY="$F" python3 stages.py d1vgm_${T} > out/d1vgm_${T}.log 2>&1
VG0=0.1 ONLY="$F" python3 stages.py d1vgp_${T} > out/d1vgp_${T}.log 2>&1
# extraction table (joint vs staged) and profile likelihood (reduced parameters)
EX_FULL="$F" EX_RED="$RED" EX_DIR=extract_${T} python3 extract_ident.py > out/extract_${T}.log 2>&1
REF_FULL="$F" python3 ident2.py "$RED" ${T}r > out/ident2_${T}r.log 2>&1
echo done > out/run_final_${T}.done
