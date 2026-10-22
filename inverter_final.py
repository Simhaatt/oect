"""Item 14: resistive-load inverter with the released Verilog-A model (oect_c1s, final parameters) compiled with ADMS into ngspice,
and with the subcircuit, same circuit as before (R_L = 100 ohm, V_DD = -0.4 V, 0/0.5 V gate pulses of 1 s)."""
import os, subprocess, numpy as np, json
SP = "/home/claude/oect/run/out/spice3"; NG = "/opt/ngsrc/ngspice_c1sk3s"
def run(dev_lines, tag, ng):
    net = f"""* inverter {tag}
{dev_lines}
VDD vdd 0 DC -0.4
RL vdd d 100
Vg g 0 PULSE(0 0.5 0.5 1m 1m 1 2 4)
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 1m 8 0 5m
.control
run
wrdata {tag}.dat v(d) v(g)
.endc
.end
"""
    open(os.path.join(SP, tag + ".cir"), "w").write(net); subprocess.run([ng, "-b", tag + ".cir"], cwd=SP, capture_output=True, timeout=600)
    return np.loadtxt(os.path.join(SP, tag + ".dat"))
a = run(".include oect_c1sk3s.lib\nX1 d g 0 oect_c1sk3s", "inverter_c1sk3s_subckt", "ngspice")
b = run(".model oectm nmos level=44\nM1 d g 0 0 oectm", "inverter_c1sk3s_va", NG)
n = min(len(a), len(b)); r = dict(vout_min=float(a[:, 1].min()), vout_max=float(a[:, 1].max()), va_vs_subckt_max_abs_V=float(np.abs(a[:n, 1] - b[:n, 1]).max()))
json.dump(r, open(os.path.join(SP, "inverter_final.json"), "w"), indent=1); print(r)
