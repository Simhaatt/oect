#!/bin/bash
# usage (from the repository root): bash pipelines/20_baselines.sh A ; bash pipelines/20_baselines.sh B   (independent; outputs in out/)
# B uses interpC1P/interpC2sPT, which it fits first. Original: pipelines/history/run_v3base.sh.
# Revision 3, baselines: the closed-form baselines (C1, C2s, diffusion B7, Bernards-type B1) with the polished protocol, seed 0.
C1="Compact closed-form 4b Veff (C1)"; C2="Compact Bernards sym (C2s)"; B7="Diffusion-type (B7)"; B1="Bernards-type (B1)"
export SEEDS=0 NTHREADS=1 POLISH=1; cd "$(dirname "$0")/../code"; mkdir -p ../out
if [ "$1" == "A" ]; then
  ONLY="$C1,$C2,$B7,$B1" python3 stages.py d1kPb > ../out/d1kPb.log 2>&1
  TR_WEIGHT=1 ONLY="$C1,$C2,$B7,$B1" python3 stages.py d1TkPb > ../out/d1TkPb.log 2>&1
  EXT_NAMES="$C1,$C2,$B7,$B1" python3 stages.py extkPb > ../out/extkPb.log 2>&1
  TR_WEIGHT=1 EXT_NAMES="$C1,$C2,$B7,$B1" python3 stages.py extTkPb > ../out/extTkPb.log 2>&1
  EPOCHS=400 P3_NAMES="$C1,$C2,$B7,$B1" python3 stages.py p3ratePb > ../out/p3ratePb.log 2>&1
  EPOCHS=400 P3_NAMES="$C1,$C2,$B7,$B1" python3 stages.py p3vdPb > ../out/p3vdPb.log 2>&1
  echo done > ../out/v3baseA.done
else
  POLISH=0 EPOCHS_D4=200 D4_DEV=Fig.S08 JOBS="C1" python3 stages.py d4chkC1 > ../out/d4chkC1.log 2>&1      # reproduces d4a/d4b? (protocol check)
  POLISH_ITERS=100 POLISH_ROUNDS=1 EPOCHS_D4=200 JOBS="C1,C2s,B7" python3 stages.py d4Pb > ../out/d4Pb.log 2>&1
  MAIN_MODEL="$C1" python3 stages.py interpC1P > ../out/interpC1P.log 2>&1
  MAIN_MODEL="$C2" TR_WEIGHT=1 python3 stages.py interpC2sPT > ../out/interpC2sPT.log 2>&1
  MAIN_MODEL="$C1" INTERP_SUB=interpC1P POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune" python3 stages.py d2c1P > ../out/d2c1P.log 2>&1
  AC_WEIGHT=1 MAIN_MODEL="$C1" INTERP_SUB=interpC1P POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune" python3 stages.py d2c1acP > ../out/d2c1acP.log 2>&1
  MAIN_MODEL="$C2" INTERP_SUB=interpC2sPT POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune" python3 stages.py d2c2sP > ../out/d2c2sP.log 2>&1
  AC_WEIGHT=1 MAIN_MODEL="$C2" INTERP_SUB=interpC2sPT POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="L2 full fine-tune" python3 stages.py d2c2sacP > ../out/d2c2sacP.log 2>&1
  POLISH_ITERS=100 POLISH_ROUNDS=1 JOBS="Diffusion-type (B7),Bernards-type (B1)" python3 stages.py d2b7P > ../out/d2b7P.log 2>&1
  echo done > ../out/v3baseB.done
fi
