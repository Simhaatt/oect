#!/bin/bash
# Revision 3, part C (after 30_rev3_optimum.sh A and B): profile likelihood of the revision-3 optimum, D2 AC check in ngspice, run time.
# Needs out/spice3/oect_c1sk3sP.lib (written by the revision-3 SPICE export; see pipelines/history/run_part3P.sh) and spice/bin/ngspice_c1sk3sP.
F="Compact closed-form sym K3 symshare (C1s)"; RED="Compact closed-form reduced K3 symshare (C1r)"; T=c1sk3sP
cd "$(dirname "$0")/../code"; export NTHREADS=1
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 0-0 > ../out/ident3_${T}_ref.log 2>&1
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 0-10 > ../out/ident3_${T}_a.log 2>&1 &
POLISH=1 python3 ident3.py "$RED" ${T}r "$F" 11-21 > ../out/ident3_${T}_b.log 2>&1 &
wait
SPDIR=spice3 ACJOBS="$T|$F|d2_$T|L2 full fine-tune;${T}ac|$F|d2ac_$T|L3 from scratch;${T}acft|$F|d2ac_$T|L2 full fine-tune" python3 ac_d2.py > ../out/ac_d2_$T.log 2>&1
TAG=$T python3 fd_runtime.py > ../out/fd_runtime_$T.log 2>&1
echo done > ../out/v3C.done
