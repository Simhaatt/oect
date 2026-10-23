"""Item 2 table (C1s vs C1t, both K = 3, symmetric drain share) for one protocol version.
python rev_item2_table.py [P]   (no argument: Adam protocol v2; P: protocol v3 with L-BFGS polish)"""
import sys, numpy as np, pandas as pd, metrics2 as M
P = sys.argv[1] if len(sys.argv) > 1 else ""
S, T = "Compact closed-form sym K3 symshare (C1s)", "Compact tied-G sym K3 symshare (C1t)"
def col(name, tag):
    r = {}
    d1 = M.d1_summary(f"d1k{P}", f"d1Tk{P}"); ex = M.ext_summary(f"extk{P}", f"extTk{P}")
    for k in ["R2_Id", "R2_Ig", "charge%", "NRMSE0.4", "NRMSE0.4+T"]: r[k] = d1.loc[name, k]
    for k in ["step_tw", "step_end", "step_charge", "step_tw+T", "step_charge+T"]: r[k] = ex.loc[name, k]
    d2 = M.G["d2_table"](M.load(f"d2_{tag}{P}"))
    for job, lab in (("L2", "ft"), ("L3", "scr")):
        g = d2[d2.model.str.contains(job)].mean(numeric_only=True)
        r[f"D2 R2 Id ({lab})"] = g.R2_id; r[f"D2 R2 Ig ({lab})"] = g.R2_ig; r[f"D2 10Hz|Id| ({lab})"] = g.R2_id_10Hz_amp; r[f"D2 10Hz|Ig| ({lab})"] = g.R2_ig_10Hz_amp
    a = M.d3_summary(f"p3rate_{tag}{P}").iloc[0]; b = M.d3_summary(f"p3vd_{tag}{P}").iloc[0]
    r["D3 rate Id"], r["D3 rate Ig"], r["D3 Vd Id"], r["D3 Vd Ig"] = a.R2_id, a.R2_ig, b.R2_id, b.R2_ig
    d4 = M.d4_summary(f"d4_{tag}{P}").iloc[0]
    r["D4 slow Id"], r["D4 10Hz|Id|"], r["D4 10Hz|Ig|"], r["D4 both>0.9"] = d4.R2_id_slow, d4.R2_id_10Hz, d4.R2_ig_10Hz, d4["both_10Hz>0.9"]
    return pd.Series(r)
D = pd.DataFrame({"C1s": col(S, "c1sk3s"), "C1t": col(T, "c1tk3s")}); D["diff (C1t-C1s)"] = D.C1t - D.C1s
print(D.to_string()); D.to_csv(f"../out/rev_item2_table{P or '_v2'}.csv")
