#!/bin/bash
# Copy the shipped stage outputs (results/out: metrics, logs, fitted parameters, netlists, figures) to out/, so that the
# tables, figures and the D5 test can be rerun without refitting everything.  usage: bash pipelines/05_use_shipped_results.sh
set -euo pipefail; cd "$(dirname "$0")/.."; mkdir -p out; cp -rn results/out/. out/; echo "copied results/out -> out (existing files kept)"
