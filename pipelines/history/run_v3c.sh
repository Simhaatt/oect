#!/bin/bash
# Revision 3, part C: after d2ac/d4 reruns -> profile likelihood (polished reference), D2 AC check, run time.
F="Compact closed-form sym K3 symshare (C1s)"; RED="Compact closed-form reduced K3 symshare (C1r)"; T=c1sk3sP
cd /home/claude/oect/run; export NTHREADS=1
while pgrep -f "stages.py d2ac_c1sk3sP" >/dev/null || pgrep -f "stages.py d4_c1tk3sP" >/dev/null; do sleep 30; done
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 0-0 > out/ident3_${T}_ref.log 2>&1
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 0-10 > out/ident3_${T}_a.log 2>&1 &
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 11-21 > out/ident3_${T}_b.log 2>&1 &
wait
SPDIR=spice3 ACJOBS="$T|$F|d2_$T|L2 full fine-tune;${T}ac|$F|d2ac_$T|L3 from scratch;${T}acft|$F|d2ac_$T|L2 full fine-tune" python3 ac_d2.py > out/ac_d2_$T.log 2>&1
while pgrep -f "run_v3.sh" >/dev/null; do sleep 30; done
TAG=$T python3 fd_runtime.py > out/fd_runtime_$T.log 2>&1
echo done > out/v3C.done
