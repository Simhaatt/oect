#!/bin/bash
# item 2: D2-D4 for C1s K3 and C1t K3 (K chosen by the pre-stated rule)
export SEEDS=0 NTHREADS=1
cd /home/claude/oect/run
for M in "Compact closed-form sym K3 (C1s)|c1sk3" "Compact tied-G sym K3 (C1t)|c1tk3"; do
  N="${M%|*}"; T="${M#*|}"
  MAIN_MODEL="$N" TR_WEIGHT=1 python3 stages.py interp_${T}T > out/interp_${T}T.log 2>&1
  MAIN_MODEL="$N" INTERP_SUB=interp_${T}T JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2_${T} > out/d2_${T}.log 2>&1
done
P="Compact closed-form sym K3 (C1s),Compact tied-G sym K3 (C1t)"
EPOCHS=400 P3_NAMES="$P" python3 stages.py p3rate_k3 > out/p3rate_k3.log 2>&1
EPOCHS=400 P3_NAMES="$P" python3 stages.py p3vd_k3 > out/p3vd_k3.log 2>&1
EPOCHS_D4=200 JOBS="M=Compact closed-form sym K3 (C1s),M=Compact tied-G sym K3 (C1t)" python3 stages.py d4_k3 > out/d4_k3.log 2>&1
echo done > out/run_k3_ext.done
