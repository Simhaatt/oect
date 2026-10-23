"""Item 5 table from out/ms_<tag>/preds.pkl.  python rev_multistart_table.py <tag>  -> out/rev_multistart_<tag>.csv"""
import sys, re, numpy as np, pandas as pd, metrics2 as M
tag = sys.argv[1]; st = M.load(f"ms_{tag}")
d1 = {k: v for k, v in st.items() if k[0] == "d1"}; ex = {k: v for k, v in st.items() if k[0] == "ext"}
T = M.G["step_table"](d1, "x"); T = T[T.condition == "normal"]; T["absvd"] = T.traj.str.split("Vd").str[1].astype(float).abs()
E = M.G["step_table"](ex, "x").merge(M.extra_metrics(ex), on=["model", "seed", "traj"])
loss = {}
for k, v in d1.items(): loss.setdefault(k[1], {})[k[2]] = v["final_loss"]
rows = []
for m in sorted(T.model.unique(), key=lambda s: int(re.search(r"start (\d+)", s).group(1))):
    t = T[T.model == m]; inn, out = t[t.absvd < .1], t[t.absvd > .1]; e = E[E.model == m]
    rows.append(dict(start=int(re.search(r"start (\d+)", m).group(1)), R2_Id=inn.R2_id.mean(), R2_Ig=inn.R2_ig.mean(), charge=inn.charge_err_pct.mean(),
                     NRMSE04=out.NRMSE_pct_id.median(), step_end=e.end_level_err_pct.median(), step_tw=e.NRMSE_timew_id.median(),
                     step_charge=e.charge_err_pct.median(), loss=np.mean(list(loss[m].values()))))
D = pd.DataFrame(rows); D.to_csv(f"../out/rev_multistart_{tag}.csv", index=False); print(D.round(3).to_string(index=False))
print(D.describe().loc[["min", "50%", "max"]].round(3).to_string())
