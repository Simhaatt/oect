#!/bin/bash
# Tables and figures of the paper from the stage outputs in out/.
# usage (from the repository root): bash pipelines/50_tables_figures.sh
# The figure scripts for the circuit checks (fig12, fig13) also read the ngspice .dat files in out/spice2, out/spice3,
# which are not shipped in results/ (size); they are written by 10_final_model.sh B.
set -uo pipefail; cd "$(dirname "$0")/../code"
python3 rev4_tables.py              > ../out/rev4_tables.log 2>&1          # K ablation, C1n vs C1tn, final summary
python3 baseline_table.py           > ../out/baseline_table.log 2>&1       # polished closed-form baselines
python3 rev_multistart_table.py c1nk3 > ../out/rev_multistart_table.log 2>&1
python3 profile_summary.py c1nk3    > ../out/profile_summary_c1nk3.log 2>&1
python3 gds_check.py "Compact closed-form norm K3 symshare (C1n)" ../out/interp_c1nk3T/models/main_all_s0.pt > ../out/gds_check.log 2>&1
python3 paper_fig_new_final_v4.py   > ../out/paper_fig_new_final_v4.log 2>&1   # fig9 (gate step), fig10 (P3HT)
python3 paper_fig12_final_v4.py     > ../out/paper_fig12_final_v4.log 2>&1     # circuit-model checks
python3 paper_fig13_final_v4.py     > ../out/paper_fig13_final_v4.log 2>&1     # ngspice vs D1, inverter
echo "tables in out/*.csv, figures in out/paper_figs_v4/ (see the .log files for any script that failed)"
