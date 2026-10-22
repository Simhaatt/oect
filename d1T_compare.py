"""Leave-one-|Vd|-out with and without the transfer anchor. python d1T_compare.py"""
import os, sys, pickle, glob, numpy as np, pandas as pd
OUT = os.environ.get("OUTA", "/home/claude/oect/run/out"); sys.argv = [sys.argv[0], OUT]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.py")).read().split("# ------------------------------------------------------------------ run")[0]
G = {}; exec(src, G)
def load(stages):
    st = {}
    for s in stages:
        p = os.path.join(OUT, s, "preds.pkl")
        if os.path.exists(p): st.update(pickle.load(open(p, "rb")))
    return st
noT = ["d1"] + sorted(os.path.basename(d) for d in glob.glob(os.path.join(OUT, "d1x*"))) + ["d1cs", "d1cr"]
T = []
for tag, stages in [("no anchor", noT), ("anchor", ["d1T", "d1Tcs", "d1Tcr"])]:
    t = G["step_table"](load(stages), tag); t = t[t.condition == "normal"]; t["protocol"] = tag; T.append(t)
T = pd.concat(T); T["absvd"] = T.traj.str.split("Vd").str[1].astype(float).abs()
T.to_csv(os.path.join(OUT, "d1T_metrics_per_traj.csv"), index=False)
inn, out = T[T.absvd < .1], T[T.absvd > .1]
cols = ["R2_id", "R2_ig", "NRMSE_pct_id", "charge_err_pct", "ig_t90_err_dec", "id_settle_err_pct"]
A = inn.groupby(["model", "protocol"])[cols].mean()
A["ext_NRMSE_id_med"] = out.groupby(["model", "protocol"])["NRMSE_pct_id"].median()
A["ext_NRMSE_ig_med"] = out.groupby(["model", "protocol"])["NRMSE_pct_ig"].median()
A["n_in"] = inn.groupby(["model", "protocol"]).size()
keep = set(T[T.protocol == "anchor"].model) | {m for m in T.model if "Bernards-hybrid" in m or "Compact Bernards" in m}
A = A.loc[[i for i in A.index if i[0] in keep]]
pd.set_option("display.width", 250); print(A.round(3).to_string()); A.to_csv(os.path.join(OUT, "d1T_summary.csv"))
