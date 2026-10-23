#!/bin/bash
# D5 test (second PEDOT:PSS laboratory, Bisquert & Keene 2025; protocol in docs/PROTOCOL_RECORD.md, "D5 test protocol").
# Needs data/build.py (writes code/d5/*.csv) and the final D1 fit out/interp_c1nk3T/ (from 10_final_model.sh B or 05_use_shipped_results.sh).
# usage (from the repository root): bash pipelines/40_d5.sh      outputs: out/d5/, out/paper_figs_v4/figS_d5.*
set -euo pipefail; cd "$(dirname "$0")/../code"; mkdir -p ../out/d5 ../out/paper_figs_v4
python3 d5/d5_check.py  > ../out/d5/d5_check.log 2>&1    # model implementation checks (transient vs oect_lib, small signal vs time domain)
python3 d5/d5_fit.py    > ../out/d5/d5_fit.log 2>&1      # headline fit (L2), default init (L3), one branch (K1), no refit (L0)
python3 d5/d5_diag2.py  > ../out/d5/d5_diag2.log 2>&1    # diagnostic done after the headline result: sweep-only and AC-only fits
python3 d5/d5_fig.py    > ../out/d5/d5_fig.log 2>&1
echo "D5 done: out/d5/d5_ac_metrics.csv, d5_sweep_metrics.csv, d5_diag_consistency.json"
