"""Diagnostic (not part of the stated protocol): fit the sweep only or the AC amplitudes only, to see whether the two
training data sets are consistent with one parameter set. Also the DC transconductance of the sweep vs the 1 Hz AC value."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/claude/oect/run/d5"); sys.argv = ["x"]
src = open("/home/claude/oect/run/d5/d5_fit.py").read(); exec(src.split("N = \"Compact")[0])
from d5_model import C1nPhys
N = "Compact closed-form norm K3 symshare (C1n)"
m = L.MODELS[N](); m.load_state_dict(torch.load("/home/claude/oect/run/out/interp_c1nk3T/models/main_all_s0.pt")); sc = pickle.load(open("/home/claude/oect/run/out/interp_c1nk3T/scaler.pkl", "rb"))
s800 = scales(800, 100)
T_ = pd.read_csv("/home/claude/oect/run/d5/d5_transfer.csv"); k = (T_.Vg - (-0.1)).abs().nsmallest(2).index
print("sweep g_m at V_G = -0.1 V (both sweep directions, mS):", T_.loc[k, "gm_01"].round(4).tolist(), "; AC 1 Hz |i_d|/v_g (mS):", round(2.1626e-3 / 0.025, 4))
def fit_part(p, w_sweep, w_ac, epochs=600):
    sw = sweep(0.1); f, mid, mig = ac("L800W100", 0.1); params = list(p.parameters())
    def lf():
        i_d, i_g = p.transient(sw["dt"], sw["vg"], sw["vd"], sw["vg0"])
        lt = ((i_d - sw["id"]) ** 2).mean() / sw["id"].var(unbiased=False) + ((i_g - sw["ig"]) ** 2).mean() / sw["ig"].var(unbiased=False)
        zd, zg = p.small_signal(VG_AC, 0.1, f, vac=VAC)
        la = ((torch.log(zd.abs()) - torch.log(torch.tensor(mid))) ** 2).mean() + ((torch.log(zg.abs()) - torch.log(torch.tensor(mig))) ** 2).mean()
        return w_sweep * lt + w_ac * la, lt, la
    opt = torch.optim.Adam(params, lr=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad(); l = lf()[0]; l.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
    for _ in range(3):
        o = torch.optim.LBFGS(params, lr=1, max_iter=400, tolerance_grad=1e-10, tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")
        def cl():
            o.zero_grad(); l = lf()[0]; l.backward(); return l
        o.step(cl)
    l, lt, la = lf(); return float(lt), float(la)
out = {}
for nm, ws, wa in (("sweep only", 1.0, 0.0), ("AC only", 0.0, 1.0)):
    p = C1nPhys.from_oect(m, sc, *s800); lt, la = fit_part(p, ws, wa)
    R, S = evaluate(p, nm); r = R[(R.device == "L800W100") & np.isclose(R.Vd, 0.1)].iloc[0]; s = S[np.isclose(S.Vd, 0.1)].iloc[0]
    out[nm] = dict(sweep_loss=lt, ac_loss=la, sweep_R2_Id=s.R2_Id, sweep_R2_Ig=s.R2_Ig, ac_MdAPE_Id=r.MdAPE_Id, ac_MdAPE_Ig=r.MdAPE_Ig, Id_ratio_1Hz=r.Id_ratio_1Hz)
print(json.dumps(out, indent=1)); json.dump(out, open("/home/claude/oect/run/out/d5/d5_diag_consistency.json", "w"), indent=1)
