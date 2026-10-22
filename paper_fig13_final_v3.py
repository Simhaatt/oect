"""Fig: C1s in ngspice against the D1 measurements, and an inverter example."""
import os, subprocess, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L
SP = os.path.join(L.OUT_DIR, "spice3"); FIG = os.path.join(L.OUT_DIR, "paper_figs_v3"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
net = """* inverter with C1s
.include oect_c1sk3sP.lib
VDD vdd 0 DC -0.4
RL vdd d 100
Vg g 0 PULSE(0 0.5 0.5 1m 1m 1 2 4)
X1 d g 0 oect_c1sk3sP
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 1m 8 0 5m
.control
run
wrdata inverter_c1sk3sP_fig.dat v(d) v(g)
.endc
.end
"""
open(os.path.join(SP, "inverter_c1sk3sP_fig.cir"), "w").write(net); subprocess.run(["ngspice", "-b", "inverter_c1sk3sP_fig.cir"], cwd=SP, capture_output=True)
inv = np.loadtxt(os.path.join(SP, "inverter_c1sk3sP_fig.dat"))
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
for j, (tid, col) in enumerate([("D1_Vd-0.05", "#1f4e9c"), ("D1_Vd+0.40", "#c0392b")]):
    o = np.loadtxt(os.path.join(SP, f"c1sk3sP_{tid}.dat")); s = L.SEQ[tid]; tm = s["t0"] + s["dt"] / 2
    ax[0].plot(tm, s["id"] * 1e3, ".", color=col, ms=1.5); ax[0].plot(o[:, 0], -o[:, 3] * 1e3, color=col, lw=0.9, label=f"$V_D$ = {tid.split('Vd')[1]} V")
    ax[1].plot(tm, s["ig"] * 1e3, ".", color=col, ms=1.5); ax[1].plot(o[:, 0], -o[:, 1] * 1e3, color=col, lw=0.9)
for a_ in ax[:2]: a_.set_xscale("symlog", linthresh=1e-2); a_.set_xlabel("t (s)")
ax[0].set_ylabel("$I_D$ (mA)"); ax[1].set_ylabel("$I_G$ (mA)"); ax[0].legend(frameon=False); ax[0].set_title("a  D1 $I_D$: ngspice (lines), measured (dots)", loc="left"); ax[1].set_title("b  D1 $I_G$", loc="left")
ax[2].plot(inv[:, 0], inv[:, 3], color="#999999", lw=0.8, label="$V_G$"); ax[2].plot(inv[:, 0], inv[:, 1], color="#1f4e9c", lw=1, label="$V_{out}$")
ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("V"); ax[2].legend(frameon=False); ax[2].set_title("c  inverter, $R_L$ = 100 Ω, $V_{DD}$ = −0.4 V", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig13_spice_c1s.pdf")); fig.savefig(os.path.join(FIG, "fig13_spice_c1s.png"), dpi=150)
print("Vout range %.4f..%.4f" % (inv[:, 1].min(), inv[:, 1].max()))
