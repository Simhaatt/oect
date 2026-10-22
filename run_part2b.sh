#!/bin/bash
F="Compact closed-form sym K3 symshare (C1s)"; T=c1sk3s; RED="Compact closed-form reduced K3 symshare (C1r)"
export SEEDS=0 NTHREADS=1; cd /home/claude/oect/run
AC_WEIGHT=1 MAIN_MODEL="$F" INTERP_SUB=interp_${T}T JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2ac_${T} > out/d2ac_${T}.log 2>&1
python3 multistart.py "$F" ${T} > out/ms_${T}.log 2>&1
VG0=-0.1 ONLY="$F" python3 stages.py d1vgm_${T} > out/d1vgm_${T}.log 2>&1
VG0=0.1 ONLY="$F" python3 stages.py d1vgp_${T} > out/d1vgp_${T}.log 2>&1
EX_FULL="$F" EX_RED="$RED" EX_DIR=extract_${T} python3 extract_ident.py > out/extract_${T}.log 2>&1
SPDIR=spice3 ACJOBS="c1sk3s|$F|d2_c1sk3s|L2 full fine-tune;c1sk3sac|$F|d2ac_c1sk3s|L3 from scratch;c1sk3sacft|$F|d2ac_c1sk3s|L2 full fine-tune" python3 ac_d2.py > out/ac_d2_c1sk3s.log 2>&1
echo done > out/part2b.done
