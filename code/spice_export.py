"""Export the closed-form compact model (C1) to an ngspice subcircuit (+ a Verilog-A text version),
check it against the PyTorch model on the D1 transients, and run a small circuit demo.
Usage: python spice_export.py [seed]"""
import os, sys, pickle, subprocess, math, json
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NAME = "Compact closed-form 4b Veff (C1)"
OD = os.path.join(L.OUT_DIR, "interpC1"); SP = os.path.join(L.OUT_DIR, "spice"); os.makedirs(SP, exist_ok=True)
sc = pickle.load(open(os.path.join(OD, "scaler.pkl"), "rb"))
m = L.MODELS[NAME](); m.load_state_dict(torch.load(os.path.join(OD, "models", f"main_all_s{SEED}.pt"))); m.eval()
P = {k: v.detach().numpy().astype(float) for k, v in m.state_dict().items()}
vd_s = float(sc.vd_s) if hasattr(sc, "vd_s") else 1.0
ns = m.ns
g = lambda k: P[k] if np.ndim(P[k]) else float(P[k])
a, b_, v, lw, c, d = (P[k] for k in ["cm_a", "cm_b", "cm_v", "cm_lw", "cm_c", "cm_d"])
C = np.exp(P["log_C"]); g0 = float(P["g0"]); g1 = P["g1"]; f0, f1 = float(P["f_logit"]), float(P["f_vd"])
leak = P["leak"]; alpha = float(P["alpha"]); vga, vgb = float(P["vg_a"]), float(P["vg_b"])
params = dict(vg_c=sc.vg_c, vg_r=sc.vg_r, vd_r=sc.vd_r, vd_s=vd_s, id_s=sc.id_s, ig_s=sc.ig_s, alpha=alpha, vg_a=vga, vg_b=vgb,
              a=a.tolist(), b=b_.tolist(), v=v.tolist(), w=np.exp(lw).tolist(), c=c.tolist(), d=d.tolist(), C=C.tolist(),
              g0=g0, g1=g1.tolist(), f0=f0, f1=f1, leak=leak.tolist())
json.dump(params, open(os.path.join(SP, f"c1_params_s{SEED}.json"), "w"), indent=1)

# ---------------------------------------------------------------- equations (physical units)
U = f"(((V(g,s)-({sc.vg_c:.9g}))/({sc.vg_r:.9g}))*({vga:.9g})+({vgb:.9g})-({alpha:.9g})*V(d,s)/({sc.vg_r:.9g}))"
def sig(x): return f"(1/(1+exp(-({x}))))"
seq = [f"(({b_[i]:.9g})+({a[i]:.9g})*{sig(f'({U}-({v[i]:.9g}))/({math.exp(lw[i]):.9g})')})" for i in range(ns)]
tau = [f"exp(({c[i]:.9g})+({d[i]:.9g})*{U})" for i in range(ns)]
dsdt = [f"(({seq[i]})-V(x{i}))/({tau[i]})" for i in range(ns)]
ich = "+".join(f"({C[i]:.9g})*{dsdt[i]}" for i in range(ns))
igexpr = f"({sc.ig_s:.9g})*(({ich})+({leak[0]:.9g})+({leak[1]:.9g})*{U})"
fexpr = sig(f"({f0:.9g})+({f1:.9g})*V(d,s)/({sc.vd_r:.9g})")
cond = f"({g0:.9g})+" + "+".join(f"({g1[i]:.9g})*V(x{i})" for i in range(ns))
idexpr = f"({sc.id_s:.9g})*((V(d,s)/({vd_s:.9g}))*({cond})-{fexpr}*({ich}))"
sub = [f"* OECT closed-form compact model (C1), trained on Zhang & Bisquert D1 (PEDOT:PSS), seed {SEED}",
       "* terminals: d g s.  Valid range: V_g 0..0.5 V, |V_d| <= 0.4 V (outside: extrapolation).",
       "* internal nodes x0..x3 hold the branch states s_i (dimensionless, as node voltages on 1 F capacitors).",
       ".subckt oect_c1 d g s"]
for i in range(ns):
    sub += [f"Cx{i} x{i} 0 1", f"Bx{i} 0 x{i} I={dsdt[i]}"]          # current into x_i = ds_i/dt * 1F
sub += [f"Bg g s I={igexpr}", f"Bd d s I={idexpr}", ".ends oect_c1"]
open(os.path.join(SP, "oect_c1.lib"), "w").write("\n".join(sub) + "\n")

# Verilog-A text (not compiled here: OpenVAF is not available in this environment)
va = ["// OECT closed-form compact model (C1). UNTESTED Verilog-A transcription of oect_c1.lib.", "`include \"disciplines.vams\"",
      "module oect_c1(d, g, s); inout d, g, s; electrical d, g, s;", f"  electrical {', '.join(f'x{i}' for i in range(ns))};",
      "  real u, ich, f;", "  analog begin",
      f"    u = ((V(g,s)-({sc.vg_c:.9g}))/({sc.vg_r:.9g}))*({vga:.9g})+({vgb:.9g})-({alpha:.9g})*V(d,s)/({sc.vg_r:.9g});"]
for i in range(ns):
    va.append(f"    I(x{i}) <+ ddt(V(x{i})) - ((({b_[i]:.9g})+({a[i]:.9g})/(1+exp(-(u-({v[i]:.9g}))/({math.exp(lw[i]):.9g}))))-V(x{i}))/exp(({c[i]:.9g})+({d[i]:.9g})*u);")
va.append("    ich = " + " + ".join(f"({C[i]:.9g})*ddt(V(x{i}))" for i in range(ns)) + ";")
va.append(f"    f = 1/(1+exp(-(({f0:.9g})+({f1:.9g})*V(d,s)/({sc.vd_r:.9g}))));")
va.append(f"    I(g,s) <+ ({sc.ig_s:.9g})*(ich + ({leak[0]:.9g}) + ({leak[1]:.9g})*u);")
va.append(f"    I(d,s) <+ ({sc.id_s:.9g})*((V(d,s)/({vd_s:.9g}))*({cond.replace('V(x', 'V(x')}) - f*ich);")
va += ["  end", "endmodule"]
open(os.path.join(SP, "oect_c1.va"), "w").write("\n".join(va) + "\n")

# ---------------------------------------------------------------- check vs PyTorch on D1 transients
def run_ngspice(net, name):
    p = os.path.join(SP, name + ".cir"); open(p, "w").write(net)
    r = subprocess.run(["ngspice", "-b", p], capture_output=True, text=True, timeout=600, cwd=SP)
    if r.returncode != 0: print(r.stdout[-2000:], r.stderr[-2000:])
    return np.loadtxt(os.path.join(SP, name + ".dat"))

rows = []; fig, ax = plt.subplots(2, 6, figsize=(24, 6.5))
for j, tid in enumerate(L.D1_IDS):
    s = L.SEQ[tid]; vd = float(s["vd"][0])
    net = f"""* check {tid}
.include oect_c1.lib
Vg g 0 PWL(0 {L.VG0} 1u 0.3 5 0.3 5.000001 0.5 10 0.5)
Vd d 0 DC {vd}
X1 d g 0 oect_c1
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 0.1m 10 0 2m uic
.control
run
wrdata {tid}.dat i(Vg) i(Vd)
.endc
.end
"""
    # initial condition: DC operating point at V_g = VG0 (uic off for op) -> use .op-based start instead
    net = net.replace(" uic", "")
    out = run_ngspice(net, tid)
    t = out[:, 0]; ig_sp = -out[:, 1]; id_sp = -out[:, 3]
    # PyTorch prediction on the log grid; compare at interval ends using interval means from spice
    pid, pig = L.predict(m, L.make_batch([s], sc), sc); pid, pig = pid[0], pig[0]
    t0, dt = s["t0"], s["dt"]; te = t0 + dt
    cum_ig = np.concatenate([[0], np.cumsum(0.5 * (ig_sp[1:] + ig_sp[:-1]) * np.diff(t))]); cum_id = np.concatenate([[0], np.cumsum(0.5 * (id_sp[1:] + id_sp[:-1]) * np.diff(t))])
    tt0 = np.clip(t0, 0, t[-1]); tt1 = np.clip(te, 0, t[-1])
    sp_ig = (np.interp(tt1, t, cum_ig) - np.interp(tt0, t, cum_ig)) / np.maximum(tt1 - tt0, 1e-12)
    sp_id = (np.interp(tt1, t, cum_id) - np.interp(tt0, t, cum_id)) / np.maximum(tt1 - tt0, 1e-12)
    ok = tt1 > tt0 + 1e-9
    rel = lambda a_, b2: float(np.sqrt(np.mean((a_[ok] - b2[ok]) ** 2)) / (np.ptp(b2[ok]) + 1e-30))
    meas_r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    rows.append(dict(traj=tid, spice_vs_torch_nrmse_id_pct=100 * rel(sp_id, pid), spice_vs_torch_nrmse_ig_pct=100 * rel(sp_ig, pig),
                     R2_id_spice_vs_meas=meas_r2(s["id"][ok], sp_id[ok]), R2_ig_spice_vs_meas=meas_r2(s["ig"][ok], sp_ig[ok])))
    tm = t0 + dt / 2
    ax[0, j].plot(tm, s["id"] * 1e3, "k.", ms=2, label="measured"); ax[0, j].plot(tm, pid * 1e3, lw=2, alpha=.6, label="PyTorch C1")
    ax[0, j].plot(tm[ok], sp_id[ok] * 1e3, "--", lw=1, label="ngspice C1")
    ax[1, j].plot(tm, s["ig"] * 1e3, "k.", ms=2); ax[1, j].plot(tm, pig * 1e3, lw=2, alpha=.6); ax[1, j].plot(tm[ok], sp_ig[ok] * 1e3, "--", lw=1)
    for a2 in ax[:, j]: a2.set_xscale("symlog", linthresh=1e-2)
    ax[0, j].set_title(tid)
ax[0, 0].legend(fontsize=7); ax[0, 0].set_ylabel("I_d (mA)"); ax[1, 0].set_ylabel("I_g (mA)")
fig.tight_layout(); fig.savefig(os.path.join(L.OUT_DIR, "figs", f"spice_check_s{SEED}.png"), dpi=110); plt.close(fig)
import pandas as pd
chk = pd.DataFrame(rows); chk.to_csv(os.path.join(SP, f"spice_check_s{SEED}.csv"), index=False); print(chk.round(4).to_string())

# ---------------------------------------------------------------- circuit demo: resistive-load inverter driven by gate pulses
demo = f"""* OECT inverter demo: R_load from V_DD to drain, gate pulse train 0 / 0.5 V
.include oect_c1.lib
VDD vdd 0 DC -0.4
RL vdd d 100
Vg g 0 PULSE(0 0.5 0.5 1m 1m 1 2 4)
X1 d g 0 oect_c1
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 1m 8 0 5m
.control
run
wrdata inverter.dat v(d) v(g) i(VDD)
.endc
.end
"""
o = run_ngspice(demo, "inverter")
fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
ax[0].plot(o[:, 0], o[:, 3], label="V_g"); ax[0].set_ylabel("V_g (V)")
ax[1].plot(o[:, 0], o[:, 1], label="V_out (drain)"); ax[1].set_ylabel("V_out (V)"); ax[1].set_xlabel("t (s)")
ax[0].set_title("ngspice: OECT (C1 compact model) with 100 Ω load to V_DD = −0.4 V"); fig.tight_layout()
fig.savefig(os.path.join(L.OUT_DIR, "figs", "spice_inverter_demo.png"), dpi=110); plt.close(fig)
print("inverter: V_out range %.4f .. %.4f V" % (o[:, 1].min(), o[:, 1].max()))
