"""Gate-step extrapolation with and without the static transfer-curve anchor. python ext_compare.py"""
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
def extra_metrics(st):
    rows = []
    for k, v in st.items():
        t = v["t0"]; lo = (t > 4.0) & (t < 5.0); hi = t >= 9.0
        dm = v["id"][hi].mean() - v["id"][lo].mean(); dp = v["pid"][hi].mean() - v["pid"][lo].mean()
        rng = v["id"].max() - v["id"].min()
        sc = t >= 5.0; tau = t[sc] - 5.0; w = v["dt"][sc]; e = (v["pid"] - v["id"])[sc]
        nr = lambda mm: 100 * np.sqrt(np.sum(w[mm] * e[mm] ** 2) / np.sum(w[mm])) / rng
        eg = (v["pig"] - v["ig"])[sc]; rg = v["ig"][sc].max() - v["ig"][sc].min()
        rows.append(dict(model=k[1], seed=k[3], traj=k[-1], step_amp_ratio=dp / dm,
                         NRMSE_timew_id=nr(tau >= 0), NRMSE_early_id=100 * np.sqrt(np.mean(e[tau < 0.05] ** 2)) / rng, NRMSE_late_id=nr(tau >= 0.05),
                         NRMSE_timew_ig=100 * np.sqrt(np.sum(w * eg ** 2) / np.sum(w)) / rg,
                         end_level_err_pct=100 * abs(v["pid"][hi].mean() - v["id"][hi].mean()) / rng))
    return pd.DataFrame(rows)
res = {}
for tag, stages in [x for x in [("no anchor", ["ext"] + [f"ext{i}" for i in range(2, 10)]), ("anchor", ["extT", "extT2", "extT3", "extT4", "extT5", "extT6"])] if any(os.path.exists(os.path.join(OUT, s)) for s in x[1])]:
    st = load(stages); T = G["step_table"](st, tag); E = extra_metrics(st)
    T = T.merge(E, on=["model", "seed", "traj"]); T["protocol"] = tag; res[tag] = T
A = pd.concat(res.values()); A.to_csv(os.path.join(OUT, "extT_metrics_per_traj.csv"), index=False)
cols = ["NRMSE_pct_id", "NRMSE_timew_id", "NRMSE_early_id", "NRMSE_late_id", "NRMSE_timew_ig", "R2_id", "NRMSE_pct_ig", "R2_ig", "end_level_err_pct", "step_amp_ratio", "charge_err_pct", "ig_t50_err_dec", "id_t50_err_dec", "peak_ig_err_pct"]
S = A.groupby(["model", "protocol"])[cols].median().round(3)
S["n"] = A.groupby(["model", "protocol"]).size()
keep = [m for m in A[A.protocol == "anchor"].model.unique()]
S = S.loc[[i for i in S.index if i[0] in keep]]
pd.set_option("display.width", 250); print(S.to_string()); S.to_csv(os.path.join(OUT, "extT_summary.csv"))
