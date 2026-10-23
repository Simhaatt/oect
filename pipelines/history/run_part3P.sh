#!/bin/bash
export NTHREADS=1; cd /home/claude/oect/run; T=c1sk3sP
python3 - <<'P'
import json, compact_spice as CS
p = json.load(open("out/spice3/oect_c1sk3sP_params.json"))
open("out/spice3/oect_c1s.va", "w").write(CS.veriloga_release(p, "oect_c1s"))
open("/home/claude/oect/va_build/adms_c1sk3sP.va", "w").write(CS.veriloga_release(p, "ekv", four_terminal=True))
P
bash /home/claude/oect/va_build/rebuild.sh /home/claude/oect/va_build/adms_c1sk3sP.va $T > out/build_$T.log 2>&1
(cd /home/claude/oect/va_build && SPDIR=spice3 python3 va_verify.py $T /opt/ngsrc/ngspice_$T > /home/claude/oect/run/out/va_verify_$T.log 2>&1)
# tight-tolerance DC grid with the compiled model (reference for the OpenVAF comparison)
cd /home/claude/oect/va_build/run_$T && sed -e 's/.options reltol=1e-4/.options reltol=1e-9 vntol=1e-12 abstol=1e-15/' -e "s/va_${T}_dcgrid.dat/va_tight_dcgrid.dat/" va_${T}_dcgrid.cir > va_tight_dcgrid.cir && /opt/ngsrc/ngspice_$T -b va_tight_dcgrid.cir > /dev/null 2>&1
cd /home/claude/oect/run
python3 ac_sym.py > out/ac_sym_$T.log 2>&1
TAG=$T python3 inverter_final.py > out/inverter_$T.log 2>&1
echo done > out/part3P.done
