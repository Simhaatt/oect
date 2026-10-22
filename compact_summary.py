"""One table for the compact-model family (C1, C1s, C1r, C2, C2s) across every test, with the hybrid references."""
import os, sys, glob, pickle, numpy as np, pandas as pd
OUT = "/home/claude/oect/run/out"; sys.argv = [sys.argv[0], OUT]
src = open("/home/claude/oect/run/analysis.py").read().split("# ------------------------------------------------------------------ run")[0]; G = {}; exec(src, G)
FAM = {"Compact closed-form 4b Veff (C1)": "C1", "Compact closed-form sym (C1s)": "C1s", "Compact closed-form reduced (C1r)": "C1r",
       "Compact Bernards 4b (C2)": "C2", "Compact Bernards sym (C2s)": "C2s", "HybridODE-KAN 4b Veff (v3)": "KAN Veff", "Bernards-hybrid KAN 4b (v4)": "BH", "GRU (B4)": "GRU"}
row = {v: {} for v in FAM.values()}
# D1 folds
T = pd.read_csv(os.path.join(OUT, "d1T_metrics_per_traj.csv")); T = T[T.model.isin(FAM)]
for (mdl, pr), g in T.groupby(["model", "protocol"]):
    k = FAM[mdl]; suf = "" if pr == "no anchor" else "+T"
    inn = g[g.absvd < .1]; ext = g[g.absvd > .1]
    row[k]["D1 R2 Id" + suf] = inn.R2_id.mean(); row[k]["D1 R2 Ig" + suf] = inn.R2_ig.mean(); row[k]["D1 charge %" + suf] = inn.charge_err_pct.mean()
    row[k]["D1 |Vd|=0.4 NRMSE %" + suf] = ext.NRMSE_pct_id.median()
E = pd.read_csv(os.path.join(OUT, "extT_metrics_per_traj.csv")); E = E[E.model.isin(FAM)]
for (mdl, pr), g in E.groupby(["model", "protocol"]):
    k = FAM[mdl]; suf = "" if pr == "no anchor" else "+T"
    row[k]["Vg step tw %" + suf] = g.NRMSE_timew_id.median(); row[k]["Vg step charge %" + suf] = g.charge_err_pct.median()
# D2
def d2(stage, label):
    st = G["load"](stage)
    if not st: return None
    t = G["d2_table"](st); t = t[t.model == label]; return t[["R2_id", "R2_ig", "R2_id_10Hz_amp", "R2_ig_10Hz_amp"]].mean() if len(t) else None
for k, stg in [("C1", "d2c1s"), ("C2", "d2c2s"), ("C1s", "d2c1sym"), ("C2s", "d2c2sym"), ("C1r", "d2c1r")]:
    for lab, tag in [("L3 from scratch", "scratch"), ("L2 full fine-tune", "pretrained")]:
        r = d2(stg, lab)
        if r is not None:
            for q in r.index: row[k][f"D2 {q} ({tag})"] = r[q]
# D3
P = pd.read_csv(os.path.join(OUT, "p3_metrics_per_traj.csv")); P = P[(P.split == "test") & P.model.isin(FAM)]
for (mdl, pr), g in P.groupby(["model", "protocol"]):
    row[FAM[mdl]][f"D3 {pr} R2 Id"] = g.R2_id.median(); row[FAM[mdl]][f"D3 {pr} R2 Ig"] = g.R2_ig.median()
# D4
D = pd.read_csv(os.path.join(OUT, "d4_metrics.csv"))
for _, r in D.iterrows():
    k = FAM.get(r.model)
    if k is None or (k in ("KAN Veff", "BH") and r.job != "L2"): continue
    for q in ["R2_id_slow", "R2_id_10Hz", "R2_ig_10Hz"]: row[k].setdefault(f"D4 {q}", []).append(r[q])
for k in row:
    for q in list(row[k]):
        if isinstance(row[k][q], list): row[k][q + " (median of devices)"] = float(np.median(row[k].pop(q)))
S = pd.DataFrame(row).T; S.to_csv(os.path.join(OUT, "compact_family_summary.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); print(S.T.round(3).to_string())
