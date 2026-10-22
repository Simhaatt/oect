#!/bin/bash
# after spice_qa for the final model: release Verilog-A (ADMS) build + verification, AC symmetry, inverter, D2 .ac comparison
export NTHREADS=1; cd /home/claude/oect/run
python3 - <<'P'
import json, compact_spice as CS
p = json.load(open("out/spice3/oect_c1sk3s_params.json"))
open("out/spice3/oect_c1s.va", "w").write(CS.veriloga_release(p, "oect_c1s"))
open("/home/claude/oect/va_build/adms_c1sk3s.va", "w").write(CS.veriloga_release(p, "ekv", four_terminal=True))
P
bash /home/claude/oect/va_build/rebuild.sh /home/claude/oect/va_build/adms_c1sk3s.va c1sk3s > out/build_c1sk3s.log 2>&1
(cd /home/claude/oect/va_build && SPDIR=spice3 python3 va_verify.py c1sk3s /opt/ngsrc/ngspice_c1sk3s > /home/claude/oect/run/out/va_verify_c1sk3s.log 2>&1)
python3 ac_sym.py > out/ac_sym.log 2>&1
python3 inverter_final.py > out/inverter_final.log 2>&1
SPDIR=spice3 ACJOBS="c1sk3s|Compact closed-form sym K3 symshare (C1s)|d2_c1sk3s|L2 full fine-tune;c1sk3sac|Compact closed-form sym K3 symshare (C1s)|d2ac_c1sk3s|L3 from scratch;c1sk3sacft|Compact closed-form sym K3 symshare (C1s)|d2ac_c1sk3s|L2 full fine-tune" python3 ac_d2.py > out/ac_d2_c1sk3s.log 2>&1
echo done > out/part3.done
