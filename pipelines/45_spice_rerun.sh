#!/bin/bash
# Rerun the shipped ngspice netlists of the final model (out/spice3/c1sk3sN_*.cir, subcircuit version) with the system
# ngspice (Ubuntu package ngspice 42), writing the .dat results that the figure scripts read. About 30 s.
# The .dat files are not shipped (size); a rerun reproduced them byte for byte.  usage: bash pipelines/45_spice_rerun.sh [tag]
set -euo pipefail; cd "$(dirname "$0")/../out/spice3"; TAG=${1:-c1sk3sN}
for c in ${TAG}_*.cir; do ngspice -b "$c" > /dev/null 2>&1 || echo "ngspice failed on $c"; done
echo "ran $(ls ${TAG}_*.cir | wc -l) netlists in out/spice3"
