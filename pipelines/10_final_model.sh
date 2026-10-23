#!/bin/bash
# Final model (revision 4): normalised-state parameterisation (C1n), Adam + L-BFGS polish, seed 0.
# usage (from the repository root): bash pipelines/10_final_model.sh A   then   bash pipelines/10_final_model.sh B
# (A and B are independent and were run in parallel; B needs spice/setup_ngspice_adms.sh to have run once, and the system ngspice.)
# Outputs go to out/ (logs out/*.log). Original: pipelines/history/run_v4.sh.
N="Compact closed-form norm K3 symshare (C1n)"; TN="Compact tied-G norm K3 symshare (C1tn)"; F="Compact closed-form sym K3 symshare (C1s)"
KS="Compact closed-form norm K1 symshare (C1n),Compact closed-form norm K2 symshare (C1n),$N,Compact closed-form norm K4 symshare (C1n),Compact closed-form norm K5 symshare (C1n),$TN"
T=c1nk3; S=c1sk3sN
set -u; export SEEDS=0 NTHREADS=1 POLISH=1; cd "$(dirname "$0")/../code"; mkdir -p ../out
if [ "$1" == "A" ]; then
  ONLY="$KS" python3 stages.py d1kN > ../out/d1kN.log 2>&1
  TR_WEIGHT=1 ONLY="$KS" python3 stages.py d1TkN > ../out/d1TkN.log 2>&1
  EXT_NAMES="$KS" python3 stages.py extkN > ../out/extkN.log 2>&1
  TR_WEIGHT=1 EXT_NAMES="$KS" python3 stages.py extTkN > ../out/extTkN.log 2>&1
  VG0=-0.1 ONLY="$N" python3 stages.py d1vgm_$T > ../out/d1vgm_$T.log 2>&1
  VG0=0.1 ONLY="$N" python3 stages.py d1vgp_$T > ../out/d1vgp_$T.log 2>&1
  python3 multistart.py "$N" $T > ../out/ms_$T.log 2>&1
  echo done > ../out/v4A.done
else
  MAIN_MODEL="$N" TR_WEIGHT=1 python3 stages.py interp_${T}T > ../out/interp_${T}T.log 2>&1
  MAIN_MODEL="$TN" TR_WEIGHT=1 python3 stages.py interp_c1tnk3T > ../out/interp_c1tnk3T.log 2>&1
  python3 convert_stage.py interp_${T}T interp_${S}T "$N" "$F" > ../out/conv_$S.log 2>&1
  # circuit model from the converted (standard-form) fit
  SPDIR=spice3 MODS=$S python3 spice_qa.py > ../out/spice3_$S.log 2>&1
  SPDIR=spice3 MODS=C1sK3sN python3 gst.py > ../out/gst3_$S.log 2>&1
  python3 - <<'P'
import json, compact_spice as CS
p = json.load(open("../out/spice3/oect_c1sk3sN_params.json"))
open("../out/spice3/oect_c1s.va", "w").write(CS.veriloga_release(p, "oect_c1s"))
open("../spice/va_build/adms_c1sk3sN.va", "w").write(CS.veriloga_release(p, "ekv", four_terminal=True))
P
  bash ../spice/rebuild.sh ../spice/va_build/adms_c1sk3sN.va $S > ../out/build_$S.log 2>&1
  SPDIR=spice3 python3 ../spice/va_verify.py $S "$PWD/../spice/bin/ngspice_$S" > ../out/va_verify_$S.log 2>&1
  (cd ../spice/va_build/run_$S && sed -e 's/.options reltol=1e-4/.options reltol=1e-9 vntol=1e-12 abstol=1e-15/' -e "s/va_${S}_dcgrid.dat/va_tight_dcgrid.dat/" va_${S}_dcgrid.cir > va_tight_dcgrid.cir && ../../bin/ngspice_$S -b va_tight_dcgrid.cir > /dev/null 2>&1)
  python3 ac_sym.py > ../out/ac_sym_$S.log 2>&1
  TAG=$S python3 inverter_final.py > ../out/inverter_$S.log 2>&1
  # other datasets
  MAIN_MODEL="$N" INTERP_SUB=interp_${T}T POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2_$T > ../out/d2_$T.log 2>&1
  AC_WEIGHT=1 MAIN_MODEL="$N" INTERP_SUB=interp_${T}T POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune,L3 from scratch" python3 stages.py d2ac_$T > ../out/d2ac_$T.log 2>&1
  MAIN_MODEL="$TN" INTERP_SUB=interp_c1tnk3T POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune" python3 stages.py d2_c1tnk3 > ../out/d2_c1tnk3.log 2>&1
  EPOCHS=400 P3_NAMES="$N,$TN" python3 stages.py p3rate_$T > ../out/p3rate_$T.log 2>&1
  EPOCHS=400 P3_NAMES="$N,$TN" python3 stages.py p3vd_$T > ../out/p3vd_$T.log 2>&1
  POLISH_ITERS=100 POLISH_ROUNDS=1 EPOCHS_D4=200 JOBS="M=$N,M=$TN" python3 stages.py d4_$T > ../out/d4_$T.log 2>&1
  for st in d2 d2ac p3vd; do python3 convert_stage.py ${st}_$T ${st}_$S "$N" "$F" >> ../out/conv_$S.log 2>&1; done
  FINAL="$F" FTAG=$S python3 phys.py > ../out/phys_$S.log 2>&1
  SPDIR=spice3 ACJOBS="$S|$F|d2_$S|L2 full fine-tune;${S}ac|$F|d2ac_$S|L3 from scratch;${S}acft|$F|d2ac_$S|L2 full fine-tune" python3 ac_d2.py > ../out/ac_d2_$S.log 2>&1
  FINAL="$N" FTAG=$T python3 d1b_test.py > ../out/d1b_$T.log 2>&1
  EX_FULL="$N" EX_RED="$N" EX_DIR=extract_$T python3 extract_ident.py > ../out/extract_$T.log 2>&1
  python3 ident3.py "$N" $T "$N" 0-10 > ../out/ident3_${T}_a.log 2>&1
  python3 ident3.py "$N" $T "$N" 11-21 > ../out/ident3_${T}_b.log 2>&1
  TAG=$S python3 fd_runtime.py > ../out/fd_runtime_$S.log 2>&1
  echo done > ../out/v4B.done
fi
