#!/bin/bash
# Quick check of the environment (about 20 s): refit the final model on all of D1 and compare with the shipped parameters.
# usage (from the repository root, after 00_data.sh): bash pipelines/01_smoke_test.sh
set -euo pipefail; cd "$(dirname "$0")/../code"; T=$(mktemp -d)
OUT_DIR=$T SEEDS=0 NTHREADS=1 POLISH=1 TR_WEIGHT=1 MAIN_MODEL="Compact closed-form norm K3 symshare (C1n)" python3 stages.py interp_c1nk3T > "$T/log.txt" 2>&1
python3 - "$T" <<'P'
import sys, torch
a = torch.load(sys.argv[1] + "/interp_c1nk3T/models/main_all_s0.pt"); b = torch.load("../results/out/interp_c1nk3T/models/main_all_s0.pt")
d = max(float((a[k].double() - b[k].double()).abs().max()) for k in b)
print("largest parameter difference from the shipped final fit: %.3g" % d, "(identical)" if d == 0 else "(other library versions or hardware give small differences)")
P
