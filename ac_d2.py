"""AC analysis in ngspice of the D2-adapted compact models vs the measured 10 Hz response of D2 (test cycle)."""
import os, pickle, subprocess, json, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L, compact_spice as CS
SP = os.path.join(L.OUT_DIR, os.environ.get("SPDIR", "spice2")); OUTA = "/home/claude/oect/run/out"
import sys; sys.argv = [sys.argv[0], OUTA]
src = open("analysis.py").read().split("# ------------------------------------------------------------------ run")[0]; G = {}; exec(src, G)
res = {}
JOBS = [("c1s", "Compact closed-form sym (C1s)", "d2c1sym", "L2 full fine-tune"), ("c2s", "Compact Bernards sym (C2s)", "d2c2sym", "L2 full fine-tune")]
if os.environ.get("ACJOBS"): JOBS = [tuple(j.split("|")) for j in os.environ["ACJOBS"].split(";")]   # tag|model|stage|label
for tag, name, st, lab in JOBS:
    m = L.MODELS[name](); m.qdir = -1.0
    m.load_state_dict(torch.load(os.path.join(OUTA, st, "models", lab.replace(" ", "_") + "_s0.pt"))); m.qdir = -1.0; m.eval()
    sc = pickle.load(open(os.path.join(OUTA, st, "scaler.pkl"), "rb")); p = CS.params(m, sc)
    open(os.path.join(SP, f"oect_{tag}_d2.lib"), "w").write(CS.subckt(p, f"oect_{tag}_d2"))
    vgs = np.round(np.arange(-0.6, 0.401, 0.02), 3); rows = []
    for vg in vgs:
        net = f"""* {tag} D2 AC
.include oect_{tag}_d2.lib
Vg g 0 DC {vg} AC 1
Vd d 0 DC 0.0102
X1 d g 0 oect_{tag}_d2
.ac lin 1 10 10
.control
run
wrdata {tag}_d2ac.dat i(Vd) i(Vg)
.endc
.end
"""
        open(os.path.join(SP, f"{tag}_d2ac.cir"), "w").write(net)
        subprocess.run(["ngspice", "-b", f"{tag}_d2ac.cir"], capture_output=True, text=True, cwd=SP, timeout=120)
        o = np.atleast_2d(np.loadtxt(os.path.join(SP, f"{tag}_d2ac.dat")))
        yd = complex(o[0, 1], o[0, 2]); yg = complex(o[0, 4], o[0, 5])
        rows.append(dict(vg=vg, gm_spice=abs(yd), yg_spice=abs(yg)))
    res[tag] = pd.DataFrame(rows)
# measured and model-transient 10 Hz amplitudes on the test cycle (D2, L2 fine-tune, seed 0)
def amps(stage, label):
    st = G["load"](stage); recs = sorted([(k, v) for k, v in st.items() if k[1] == label and k[3] == 0], key=lambda x: x[0][-1]); out = {q: [] for q in ["vg", "ad", "pad", "ag", "pag"]}
    for k, r in recs:
        t = r["t0"]; b = r["burn"]; vg = r["vg"]
        for q, qq in [("id", "ad"), ("pid", "pad"), ("ig", "ag"), ("pig", "pag")]:
            a, _ = G["lockin"](r[q] - r[q].mean(), t); out[qq].append(a[b:] / 0.010)
        out["vg"].append(G["lowpass"](vg, t)[b:])
    return {q: np.concatenate(v) for q, v in out.items()}
meas = {tag: amps(st, lab) for tag, name, st, lab in JOBS}
pickle.dump(dict(spice=res, meas=meas), open(os.path.join(SP, "d2_ac.pkl"), "wb"))
# agreement of the equilibrium AC prediction with the measured amplitude, binned by gate voltage
summ = []
for tag in res:
    M = meas[tag]; bins = np.round(M["vg"] / 0.02) * 0.02
    dfm = pd.DataFrame(dict(vg=np.round(bins, 3), gm=M["ad"], yg=M["ag"], pgm=M["pad"], pyg=M["pag"])).groupby("vg").mean().reset_index()
    j = dfm.merge(res[tag], on="vg")
    r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    summ.append(dict(model=tag, peak_gm_meas=float(j.gm.max()), peak_gm_spice=float(j.gm_spice.max()), R2_gm_spice_eq=r2(j.gm, j.gm_spice), R2_yg_spice_eq=r2(j.yg, j.yg_spice), R2_gm_transient=r2(j.gm, j.pgm), R2_yg_transient=r2(j.yg, j.pyg),
                     n_bins=len(j)))
S = pd.DataFrame(summ); S.to_csv(os.path.join(SP, "d2_ac_summary.csv"), index=False); print(S.round(3).to_string())
