#!/bin/bash
# Rebuild ngspice with another Verilog-A file in the ADMS "ekv" slot (after spice/setup_ngspice_adms.sh has run once).
# usage: bash spice/rebuild.sh <model.va> <tag>   ->  spice/bin/ngspice_<tag>
# The module must be named "ekv" with terminals (d g s b); compact_spice.veriloga_release(p, "ekv", four_terminal=True) writes one.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); NG=$HERE/src/ngspice-42+ds; VA=$(realpath "$1"); TAG=$2
cp "$VA" "$NG/src/spicelib/devices/adms/ekv/admsva/ekv.va"
cd "$NG/build/src/spicelib/devices/adms/ekv" && rm -f ekv*.c ekv*.h ekv.hxx *.lo *.la
cd "$NG/build" && make -j"$(nproc)" > "$HERE/src/make_$TAG.log" 2>&1
mkdir -p "$HERE/bin"; cp src/ngspice "$HERE/bin/ngspice_$TAG"
echo "built $HERE/bin/ngspice_$TAG"
