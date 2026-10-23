"""Item 10: AC source/drain symmetry test (McAndrew 2006). The device is placed between nodes a and c once as (d=a, s=c) and once
swapped (d=c, s=a), with a at +Vx and c at -Vx and the gate fixed. A symmetric model gives the same small-signal terminal currents
(gate, a, c) in both orientations for an AC drive on the gate and, separately, on node a. Reported: max relative difference of the
complex admittances over 1 mHz - 1 kHz, Vg = 0.1, 0.3, 0.5 V, Vx = 0.05, 0.2 V."""
import os, subprocess, numpy as np, pandas as pd
SP = "/home/claude/oect/run/out"
MODELS = {"C1s K3, normalised fit (final v4)": ("spice3", "oect_c1sk3sN"), "C1s K3 sym-share, polished (final v3)": ("spice3", "oect_c1sk3sP"), "C1s K3 sym-share (v2)": ("spice3", "oect_c1sk3s"), "C1s K3 old share": ("spice3", "oect_c1sk3"), "C1s K4 old share (paper v1)": ("spice2", "oect_c1s"), "C1 (alpha fitted)": ("spice2", "oect_c1")}
def run(lib_dir, sub, vg, vx, swap, drive):
    tag = f"acs_{sub}_{vg}_{vx}_{int(swap)}_{drive}"
    inst = f"X1 c g a {sub}" if swap else f"X1 a g c {sub}"
    acg = "AC 1" if drive == "g" else ""; aca = "AC 1" if drive == "a" else ""
    net = f"""* AC symmetry
.include {sub}.lib
Vg g 0 DC {vg} {acg}
Va a 0 DC {vx} {aca}
Vc c 0 DC {-vx}
{inst}
.ac dec 10 1m 1k
.control
run
wrdata {tag}.dat i(Vg) i(Va) i(Vc)
.endc
.end
"""
    p = os.path.join(SP, lib_dir, tag + ".cir"); open(p, "w").write(net)
    subprocess.run(["ngspice", "-b", p], capture_output=True, text=True, cwd=os.path.join(SP, lib_dir), timeout=300)
    d = np.loadtxt(os.path.join(SP, lib_dir, tag + ".dat"))     # columns: f, re, im for each vector (wrdata repeats the scale)
    f = d[:, 0]; cur = [d[:, 1 + 3 * k] + 1j * d[:, 2 + 3 * k] for k in range(3)]
    return f, np.stack(cur)
rows = []
for lab, (lib_dir, sub) in MODELS.items():
    for vg in (0.1, 0.3, 0.5):
        for vx in (0.05, 0.2):
            for drive in ("g", "a"):
                f, y1 = run(lib_dir, sub, vg, vx, False, drive); _, y2 = run(lib_dir, sub, vg, vx, True, drive)
                rel = np.abs(y1 - y2).max() / np.abs(y1).max()
                rows.append(dict(model=lab, vg=vg, vx=vx, drive=drive, max_rel_diff=rel))
D = pd.DataFrame(rows); D.to_csv(os.path.join(SP, "spice3", "ac_symmetry.csv"), index=False)
pd.set_option("display.width", 200); print(D.groupby("model").max_rel_diff.agg(["max", "median"])); print(D.to_string())
