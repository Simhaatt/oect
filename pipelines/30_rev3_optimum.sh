#!/bin/bash
# The revision-3 optimum of the same equations (standard coordinates, J = 76.4), used for the two-optima comparison.
# usage: bash pipelines/30_rev3_optimum.sh A ; ... B ; then bash pipelines/31_rev3_optimum_c.sh. Original: pipelines/history/run_v3.sh.
# Revision 3 (protocol with L-BFGS polish). usage: run_v3.sh A|B   (two chains in parallel)
F="Compact closed-form sym K3 symshare (C1s)"; RED="Compact closed-form reduced K3 symshare (C1r)"; T=c1sk3sP
export SEEDS=0 NTHREADS=1 POLISH=1; cd "$(dirname "$0")/../code"; mkdir -p ../out
if [ "$1" == "A" ]; then
  MAIN_MODEL="$F" TR_WEIGHT=1 python3 stages.py interp_${T}T > ../out/interp_${T}T.log 2>&1
  MAIN_MODEL="$F" INTERP_SUB=interp_${T}T POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2_${T} > ../out/d2_${T}.log 2>&1
  AC_WEIGHT=1 MAIN_MODEL="$F" INTERP_SUB=interp_${T}T POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2ac_${T} > ../out/d2ac_${T}.log 2>&1
  POLISH_ITERS=100 POLISH_ROUNDS=1 EPOCHS_D4=200 JOBS="M=$F" python3 stages.py d4_${T} > ../out/d4_${T}.log 2>&1
  FINAL="$F" FTAG=$T python3 d1b_test.py > ../out/d1b_${T}.log 2>&1
  FINAL="$F" FTAG=$T python3 phys.py > ../out/phys_${T}.log 2>&1
  echo done > ../out/v3A.done
else
  EPOCHS=400 P3_NAMES="$F" python3 stages.py p3rate_${T} > ../out/p3rate_${T}.log 2>&1
  EPOCHS=400 P3_NAMES="$F" python3 stages.py p3vd_${T} > ../out/p3vd_${T}.log 2>&1
  VG0=-0.1 ONLY="$F" python3 stages.py d1vgm_${T} > ../out/d1vgm_${T}.log 2>&1
  VG0=0.1 ONLY="$F" python3 stages.py d1vgp_${T} > ../out/d1vgp_${T}.log 2>&1
  EX_FULL="$F" EX_RED="$RED" EX_DIR=extract_${T} python3 extract_ident.py > ../out/extract_${T}.log 2>&1
  python3 multistart.py "$F" ${T} > ../out/ms_${T}.log 2>&1
  echo done > ../out/v3B.done
fi
