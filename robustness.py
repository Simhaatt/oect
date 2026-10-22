"""Compare model ranking and metrics under different assumed pre-step gate levels (V0 = -0.1, 0, +0.1 V), seeds 0 and 1."""
import sys, os, pickle, numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/oect/run/out"
sys.argv = [sys.argv[0], OUT]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.py")).read().split("# ------------------------------------------------------------------ run")[0]
G = {}; exec(src, G)
def load(stage):
    p = os.path.join(OUT, stage, "preds.pkl"); return pickle.load(open(p, "rb")) if os.path.exists(p) else {}
MODELS = ["HybridODE-KAN 4-branch (var.)", "HybridODE-KAN 4b Veff (v3)", "Compact closed-form 4b Veff (C1)", "Diffusion-type (B7)", "GRU (B4)"]
base = load("d1")
import glob
for d in sorted(glob.glob(os.path.join(OUT, "d1x*"))): base.update(load(os.path.basename(d)))
base = {k: v for k, v in base.items() if k[1] in MODELS and k[3] in (0, 1)}
rows = []
for v0, st in [(0.0, base), (-0.1, load("d1v0m")), (0.1, load("d1v0p"))]:
    if not st: continue
    t = G["step_table"](st, "d1"); t = t[t.condition == "normal"]; t["absvd"] = t.traj.str.split("Vd").str[1].astype(float).abs(); t["V0"] = v0
    rows.append(t)
T = pd.concat(rows); T.to_csv(os.path.join(OUT, "robustness_v0_per_traj.csv"), index=False)
inn = T[T.absvd < .1]; out = T[T.absvd > .1]
A = inn.groupby(["V0", "model"])[["R2_id", "R2_ig", "NRMSE_pct_id", "charge_err_pct", "ig_t90_err_dec"]].mean()
A["ext_NRMSE_id_med"] = out.groupby(["V0", "model"])["NRMSE_pct_id"].median()
A.to_csv(os.path.join(OUT, "robustness_v0_summary.csv"))
pd.set_option("display.width", 200); print(A.round(3).to_string())
# rank stability
for met in ["R2_id", "charge_err_pct", "ext_NRMSE_id_med"]:
    piv = A[met].unstack(0); asc = met != "R2_id"
    print("\n", met, "ranks by V0:\n", piv.rank(ascending=asc).to_string())
