"""Revision 4 tables: K ablation, C1n vs C1tn (item 2), final-model summary (normalised parameterisation)."""
import numpy as np, pandas as pd, metrics2 as M
pd.set_option("display.width", 250)
N, TN = "Compact closed-form norm K3 symshare (C1n)", "Compact tied-G norm K3 symshare (C1tn)"
d1 = M.d1_summary("d1kN", "d1TkN"); ex = M.ext_summary("extkN", "extTkN")
K = d1.join(ex); K.to_csv("../out/rev4_k_ablation.csv"); print(K[["R2_Id", "R2_Ig", "charge%", "NRMSE0.4", "R2_Id+T", "R2_Ig+T", "NRMSE0.4+T", "step_tw", "step_end", "step_charge", "step_tw+T", "step_charge+T"]].round(3).to_string())
def col(name, d2stage, d2lab="L2"):
    r = {k: K.loc[name, k] for k in ["R2_Id", "R2_Ig", "charge%", "NRMSE0.4", "NRMSE0.4+T", "step_tw", "step_early", "step_end", "step_charge", "step_tw+T", "step_charge+T"]}
    t = M.G["d2_table"](M.load(d2stage)); g = t[t.model.str.contains(d2lab)].mean(numeric_only=True)
    r.update({"D2 R2 Id": g.R2_id, "D2 R2 Ig": g.R2_ig, "D2 10Hz|Id|": g.R2_id_10Hz_amp, "D2 10Hz|Ig|": g.R2_ig_10Hz_amp, "D2 phase deg": g.ig_phase_err_deg})
    a = M.d3_table("p3rate_c1nk3"); a = a[a.model == name]; b = M.d3_table("p3vd_c1nk3"); b = b[b.model == name]
    r.update({"D3 rate Id": a.R2_id.median(), "D3 rate Ig": a.R2_ig.median(), "D3 Vd Id": b.R2_id.median(), "D3 Vd Ig": b.R2_ig.median()})
    D = M.d4_table("d4_c1nk3"); D = D[D.model == name]
    r.update({"D4 slow Id": D.R2_id_slow.median(), "D4 10Hz|Id|": D.R2_id_10Hz.median(), "D4 10Hz|Ig|": D.R2_ig_10Hz.median(), "D4 both>0.9": int(((D.R2_id_10Hz > .9) & (D.R2_ig_10Hz > .9)).sum())})
    return pd.Series(r)
T = pd.DataFrame({"C1n (AC loss on D2)": col(N, "d2ac_c1nk3"), "C1n (no AC loss)": col(N, "d2_c1nk3"), "C1tn (no AC loss)": col(TN, "d2_c1tnk3")})
T["C1tn - C1n (no AC)"] = T["C1tn (no AC loss)"] - T["C1n (no AC loss)"]
T.to_csv("../out/rev4_item2_summary.csv"); print(T.round(3).to_string())
for s in ["d2_c1nk3", "d2ac_c1nk3"]:
    print(s); print(M.G["d2_table"](M.load(s)).groupby("model")[["R2_id", "R2_ig", "R2_id_10Hz_amp", "R2_ig_10Hz_amp", "ig_phase_err_deg"]].mean().round(3))
D = M.d4_table("d4_c1nk3"); print(D[D.model == N][["device", "R2_id_slow", "R2_id_10Hz", "R2_ig_10Hz"]].round(3).to_string(index=False))
