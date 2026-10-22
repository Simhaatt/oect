"""Item 13: run time of a 1D finite-difference ion-diffusion OECT model (method of lines: N-segment RC ladder through the film
thickness, Bernards drain term on the total stored charge) against the compact model, both in ngspice 42 on the same 10 s D1
gate waveform (0 -> 0.3 V at 0 s, 0.3 -> 0.5 V at 5 s, V_D = -0.05 V), same options and maximum time step (2 ms).
Diffusion parameters from the D1 source study: d = 200 nm, D_ion = 5e-9 cm^2/s (tau_d = d^2/D = 0.08 s); W = 1 mm, L = 50 um."""
import os, time, subprocess, numpy as np, pandas as pd
SP = "/home/claude/oect/run/out/spice3"; os.makedirs(SP, exist_ok=True)
d, D, W, Lc = 200e-7, 5e-9, 0.1, 50e-4                     # cm
Cv = 39.0                                                 # F/cm^3 (PEDOT:PSS, Inal et al. 2017), used only to set the RC scale
Ctot = Cv * W * Lc * d; tau = d * d / D
def ladder(N):
    Rseg = tau / (Ctot) / N; Cseg = Ctot / N              # R_total * C_total = tau  (diffusion time of the film)
    lines = [f"* FD diffusion OECT, N = {N}", ".subckt fdoect d g s", f"Rel g n0 {Rseg/2:.6g}"]
    for i in range(N):
        lines += [f"C{i} n{i} s {Cseg:.6g}"]
        if i < N - 1: lines += [f"R{i} n{i} n{i+1} {Rseg:.6g}"]
    q = "+".join(f"V(n{i},s)" for i in range(N))
    lines += [f"Bd d s I=V(d,s)*(0.0146 - 0.0146*({q})/{N}/0.6)", ".ends"]   # G falls with the mean ionic charge (Bernards)
    return "\n".join(lines) + "\n"
def run(lib, sub, tag):
    open(os.path.join(SP, f"{tag}.lib"), "w").write(lib)
    net = f"""* runtime {tag}
.include {tag}.lib
Vg g 0 PWL(0 0 1u 0.3 5 0.3 5.000001 0.5 10 0.5)
Vd d 0 DC -0.05
X1 d g 0 {sub}
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 0.1m 10 0 2m
.control
run
wrdata {tag}.dat i(Vd)
.endc
.end
"""
    p = os.path.join(SP, f"{tag}.cir"); open(p, "w").write(net); ts = []
    for rep in range(3):
        t0 = time.time(); subprocess.run(["ngspice", "-b", p], capture_output=True, cwd=SP, timeout=1200); ts.append(time.time() - t0)
    return float(np.median(ts))
rows = []
for N in (25, 50, 100, 200, 400):
    rows.append(dict(model=f"FD diffusion, N = {N}", nodes=N, seconds=run(ladder(N), "fdoect", f"fd{N}")))
TAG = os.environ.get("TAG", "c1sk3s"); comp = open(os.path.join(SP, f"oect_{TAG}.lib")).read()
rows.append(dict(model="compact C1s (K = 3), subcircuit", nodes=3, seconds=run(comp, f"oect_{TAG}", f"rt_{TAG}")))
va = open(os.path.join(SP, f"rt_{TAG}.cir")).read().replace(f".include rt_{TAG}.lib", ".model oectm nmos level=44").replace(f"X1 d g 0 oect_{TAG}", "M1 d g 0 0 oectm").replace(f"rt_{TAG}.dat", f"rt_va_{TAG}.dat")
open(os.path.join(SP, f"rt_va_{TAG}.cir"), "w").write(va); ts = []
for rep in range(3):
    t0 = time.time(); subprocess.run([f"/opt/ngsrc/ngspice_{TAG}", "-b", f"rt_va_{TAG}.cir"], capture_output=True, cwd=SP); ts.append(time.time() - t0)
rows.append(dict(model="compact C1s (K = 3), compiled Verilog-A (ADMS)", nodes=3, seconds=float(np.median(ts))))
D_ = pd.DataFrame(rows); D_.to_csv(os.path.join(SP, f"fd_runtime_{TAG}.csv"), index=False); print(D_.to_string())
