"""Closed-form baselines, Adam only (revision 2 protocol) vs Adam + L-BFGS (revision 3 protocol), seed 0 in both.
-> out/rev3_baselines_polished.csv"""
import numpy as np, pandas as pd, metrics2 as M
C1, C2, B7, B1 = "Compact closed-form 4b Veff (C1)", "Compact Bernards sym (C2s)", "Diffusion-type (B7)", "Bernards-type (B1)"
OLD = {C1: dict(d1="d1xg", d1T="d1T", ext="ext5", extT="extT", d2=("d2c1", "L2 full fine-tune"), d4="d4a"),
       C2: dict(d1="d1cs", d1T="d1Tcs", ext="ext8", extT="extT5", d2=("d2c2s", "L2 full fine-tune"), d4="d4cs"),
       B7: dict(d1="d1xf", d1T="d1T", ext="ext4", extT="extT", d2=("d2b7", "Diffusion-type (B7)"), d4="d4a"),
       B1: dict(d1="d1", d1T=None, ext="ext", extT="extT", d2=("d2", "Bernards-type (B1)"), d4=None)}
NEW = {m: dict(d1="d1kPb", d1T="d1TkPb", ext="extkPb", extT="extTkPb", d4="d4Pb") for m in OLD}
NEW[C1]["d2"] = ("d2c1P", "L2 full fine-tune"); NEW[C2]["d2"] = ("d2c2sP", "L2 full fine-tune"); NEW[B7]["d2"] = ("d2b7P", "Diffusion-type (B7)"); NEW[B1]["d2"] = ("d2b7P", "Bernards-type (B1)")
NEW[B1]["d1T"] = "d1TkPb" ; NEW[B1]["d4"] = None
def s0(T): return T[T.seed == 0]
def d1(stage, m):
    if stage is None: return {}
    T = s0(M.d1_table(stage)); T = T[T.model == m]
    if T.empty: return {}
    inn, ext = T[T.absvd < .1], T[T.absvd > .1]
    return dict(R2_Id=inn.R2_id.mean(), R2_Ig=inn.R2_ig.mean(), charge=inn.charge_err_pct.mean(), NRMSE04=ext.NRMSE_pct_id.median())
def ext(stage, m):
    st = {k: v for k, v in M.load(stage).items() if k[1] == m and k[3] == 0}
    if not st: return {}
    T = M.G["step_table"](st, "x").merge(M.extra_metrics(st), on=["model", "seed", "traj"])
    return dict(step_tw=T.NRMSE_timew_id.median(), step_end=T.end_level_err_pct.median(), step_charge=T.charge_err_pct.median())
def d2(spec):
    stage, lab = spec; t = M.G["d2_table"](M.load(stage)); t = t[(t.model == lab) & (t.seed == 0)] if "seed" in t else t[t.model == lab]
    return {} if t.empty else dict(D2_Id=t.R2_id.mean(), D2_Ig=t.R2_ig.mean(), D2_10Hz_Id=t.R2_id_10Hz_amp.mean(), D2_10Hz_Ig=t.R2_ig_10Hz_amp.mean())
def d3(stage, m):
    t = M.d3_table(stage); t = t[t.model == m]
    return {} if t.empty else dict(R2_id=t.R2_id.median(), R2_ig=t.R2_ig.median())
def d4(stage, m):
    if stage is None: return {}
    D = M.d4_table(stage); D = D[D.model.str.startswith(m) & (D.seed == 0)]
    return {} if D.empty else dict(D4_slow=D.R2_id_slow.median(), D4_10Hz_Ig=D.R2_ig_10Hz.median(), D4_both=int(((D.R2_id_10Hz > .9) & (D.R2_ig_10Hz > .9)).sum()))
rows = []
for m in OLD:
    for prot, S, p3 in (("Adam (rev. 2)", OLD[m], ("p3rate", "p3vd")), ("Adam + L-BFGS (rev. 3)", NEW[m], ("p3ratePb", "p3vdPb"))):
        r = dict(model=m, protocol=prot); r.update(d1(S["d1"], m))
        t = d1(S["d1T"], m); r["NRMSE04+T"] = t.get("NRMSE04", np.nan)
        r.update(ext(S["ext"], m)); e = ext(S["extT"], m); r["step_tw+T"] = e.get("step_tw", np.nan); r["step_charge+T"] = e.get("step_charge", np.nan)
        r.update(d2(S["d2"]))
        a = d3(p3[0], m); b = d3(p3[1], m); r.update({"D3rate_Id": a.get("R2_id"), "D3rate_Ig": a.get("R2_ig"), "D3vd_Id": b.get("R2_id"), "D3vd_Ig": b.get("R2_ig")})
        r.update(d4(S["d4"], m)); rows.append(r)
D = pd.DataFrame(rows); D.to_csv("../out/rev3_baselines_polished.csv", index=False)
pd.set_option("display.width", 250); print(D.round(3).to_string(index=False))
