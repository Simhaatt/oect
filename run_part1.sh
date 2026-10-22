#!/bin/bash
# D1 full fit (transfer shape) -> D2 (fine-tune, scratch), D3 (both splits), D4.  usage: run_part1.sh "<model>" <tag>
F="$1"; T="$2"; export SEEDS=0 NTHREADS=1; cd /home/claude/oect/run
MAIN_MODEL="$F" TR_WEIGHT=1 python3 stages.py interp_${T}T > out/interp_${T}T.log 2>&1
MAIN_MODEL="$F" INTERP_SUB=interp_${T}T JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2_${T} > out/d2_${T}.log 2>&1
EPOCHS=400 P3_NAMES="$F" python3 stages.py p3rate_${T} > out/p3rate_${T}.log 2>&1
EPOCHS=400 P3_NAMES="$F" python3 stages.py p3vd_${T} > out/p3vd_${T}.log 2>&1
EPOCHS_D4=200 JOBS="M=$F" python3 stages.py d4_${T} > out/d4_${T}.log 2>&1
echo done > out/part1_${T}.done
