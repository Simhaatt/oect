"""D5 test (protocol in run/FREEZE.md, 'D5 test protocol'). Fits on the L = 800 um, W = 100 um device at V_D = 0.1 V
(transfer sweep as a transient + AC amplitudes 1-28 Hz), then predicts V_D = 0.6 V and five other channel geometries."""
import sys, json, pickle, math, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/claude/oect/run"); sys.path.insert(0, "/home/claude/oect/run/d5")
import oect_lib as L
from d5_model import C1nPhys
torch.set_default_dtype(torch.float64)
OUT = "/home/claude/oect/run/out/d5"; import os; os.makedirs(OUT, exist_ok=True)
VAC, VG_AC, FMAX = 0.025, -0.1, 30.0
A = pd.read_csv("/home/claude/oect/run/d5/d5_ac.csv"); A["mod_ig"] = np.hypot(A.ig_re, A.ig_im)      # |i_g| from its parts (one block's modulus column is mislabelled)
A = A[A.f <= FMAX]
T = pd.read_csv("/home/claude/oect/run/d5/d5_transfer.csv")
GEO = {"L800W100": (800, 100), "L100W100": (100, 100), "L100W200": (100, 200), "L100W400": (100, 400), "L200W100": (200, 100), "L400W100": (400, 100)}
D1 = dict(L=50.0, W=1000.0, d=200.0); D5d = 224.0
def scales(Lum, Wum): return (Wum * D5d / Lum) / (D1["W"] * D1["d"] / D1["L"]), (Wum * Lum * D5d) / (D1["W"] * D1["L"] * D1["d"])
def ac(dev, vd):
    g = A[(A.device == dev) & (np.isclose(A.Vd, vd))].sort_values("f"); return g.f.values, g.mod_id.values * 1e-6, g.mod_ig.values * 1e-6
def sweep(vd):
    c = "01" if vd == 0.1 else "06"; t = T.t_s.values; dt = np.diff(np.concatenate([[t[0] - 0.05], t]))
    return dict(dt=torch.tensor(dt), vg=torch.tensor(T.Vg.values), vd=torch.full((len(t),), vd), id=torch.tensor(T[f"Id_{c}_mA"].values * 1e-3), ig=torch.tensor(T[f"Ig_{c}"].values * 1e-6), vg0=float(T.Vg.values[0]))
def r2(y, p): y, p = np.asarray(y), np.asarray(p); return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
def loss(p, sw, f, mid, mig):
    i_d, i_g = p.transient(sw["dt"], sw["vg"], sw["vd"], sw["vg0"])
    lt = ((i_d - sw["id"]) ** 2).mean() / sw["id"].var(unbiased=False) + ((i_g - sw["ig"]) ** 2).mean() / sw["ig"].var(unbiased=False)
    zd, zg = p.small_signal(VG_AC, 0.1, f, vac=VAC)
    la = ((torch.log(zd.abs()) - torch.log(torch.tensor(mid))) ** 2).mean() + ((torch.log(zg.abs()) - torch.log(torch.tensor(mig))) ** 2).mean()
    return lt + la, float(lt), float(la)
def fit(p, epochs=600, lr=1e-2):
    sw = sweep(0.1); f, mid, mig = ac("L800W100", 0.1); params = list(p.parameters())
    opt = torch.optim.Adam(params, lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad(); l = loss(p, sw, f, mid, mig)[0]; l.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
    J_adam = float(loss(p, sw, f, mid, mig)[0])
    for _ in range(3):                                   # L-BFGS polish, as in the version-3/4 protocol
        o = torch.optim.LBFGS(params, lr=1, max_iter=400, tolerance_grad=1e-10, tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")
        def cl():
            o.zero_grad(); l = loss(p, sw, f, mid, mig)[0]; l.backward(); return l
        before = float(loss(p, sw, f, mid, mig)[0]); o.step(cl); after = float(loss(p, sw, f, mid, mig)[0])
        if abs(before - after) < 1e-9 * max(1.0, abs(before)): break
    return J_adam, loss(p, sw, f, mid, mig)
def evaluate(p, tag, quasi=False):
    rows = []
    for dev, (Lum, Wum) in GEO.items():
        for vd in (0.1, 0.6):
            if not ((A.device == dev) & np.isclose(A.Vd, vd)).any(): continue
            idsc, igsc = scales(Lum, Wum); base = scales(800, 100)
            q = C1nPhys(K=p.K, ID0=p.ID0 * idsc / base[0], IG0=p.IG0 * igsc / base[1]); q.load_state_dict(p.state_dict())
            f, mid, mig = ac(dev, vd); zd, zg = q.small_signal(VG_AC, vd, f, vac=VAC, quasi_static=quasi)
            pd_, pg_ = zd.abs().detach().numpy(), zg.abs().detach().numpy()
            k1, k10 = int(np.argmin(abs(f - 1))), int(np.argmin(abs(f - 10)))
            role = "train" if (dev == "L800W100" and vd == 0.1) else ("test: V_D 6x" if dev == "L800W100" else "test: geometry")
            rows.append(dict(model=tag, device=dev, Vd=vd, role=role, R2_lnId=r2(np.log(mid), np.log(pd_)), R2_lnIg=r2(np.log(mig), np.log(pg_)),
                             MdAPE_Id=float(np.median(abs(pd_ / mid - 1)) * 100), MdAPE_Ig=float(np.median(abs(pg_ / mig - 1)) * 100),
                             Id_ratio_1Hz=float(pd_[k1] / mid[k1]), Id_ratio_10Hz=float(pd_[k10] / mid[k10]), Ig_ratio_1Hz=float(pg_[k1] / mig[k1]), Ig_ratio_10Hz=float(pg_[k10] / mig[k10])))
    tr = []
    if not quasi:
        for vd in (0.1, 0.6):
            sw = sweep(vd); i_d, i_g = p.transient(sw["dt"], sw["vg"], sw["vd"], sw["vg0"])
            tr.append(dict(model=tag, Vd=vd, role="train" if vd == 0.1 else "test: V_D 6x", R2_Id=r2(sw["id"].numpy(), i_d.detach().numpy()), R2_Ig=r2(sw["ig"].numpy(), i_g.detach().numpy())))
    return pd.DataFrame(rows), pd.DataFrame(tr)
N = "Compact closed-form norm K3 symshare (C1n)"
m = L.MODELS[N](); m.load_state_dict(torch.load("/home/claude/oect/run/out/interp_c1nk3T/models/main_all_s0.pt")); sc = pickle.load(open("/home/claude/oect/run/out/interp_c1nk3T/scaler.pkl", "rb"))
s800 = scales(800, 100); print("geometry scales D1 -> D5 (L800 W100): drain conductance x%.4f, gate charge x%.3f" % s800)
res, trs, info = [], [], {}
p0 = C1nPhys.from_oect(m, sc, *s800); a, b = evaluate(p0, "L0: D1 fit scaled, no refit"); res.append(a); trs.append(b)
torch.manual_seed(0)
p2 = C1nPhys.from_oect(m, sc, *s800); J = fit(p2); info["L2"] = dict(J_adam=J[0], J=float(J[1][0]), L_sweep=J[1][1], L_ac=J[1][2]); a, b = evaluate(p2, "L2: from D1, refit (headline)"); res.append(a); trs.append(b)
a, b = evaluate(p2, "L2 quasi-static limit", quasi=True); res.append(a)
p3 = C1nPhys(K=3, ID0=p0.ID0, IG0=p0.IG0); J = fit(p3); info["L3"] = dict(J_adam=J[0], J=float(J[1][0]), L_sweep=J[1][1], L_ac=J[1][2]); a, b = evaluate(p3, "L3: default init"); res.append(a); trs.append(b)
p1 = C1nPhys(K=1, ID0=p0.ID0, IG0=p0.IG0); J = fit(p1); info["K1"] = dict(J_adam=J[0], J=float(J[1][0]), L_sweep=J[1][1], L_ac=J[1][2]); a, b = evaluate(p1, "K1: one branch, default init"); res.append(a); trs.append(b)
R = pd.concat(res, ignore_index=True); S = pd.concat(trs, ignore_index=True)
R.to_csv(f"{OUT}/d5_ac_metrics.csv", index=False); S.to_csv(f"{OUT}/d5_sweep_metrics.csv", index=False); json.dump(info, open(f"{OUT}/d5_fit_info.json", "w"), indent=1)
for nm, p in (("L2", p2), ("L3", p3), ("K1", p1), ("L0", p0)):
    torch.save({"state": p.state_dict(), "ID0": p.ID0, "IG0": p.IG0, "K": p.K}, f"{OUT}/d5_{nm}.pt")
pd.set_option("display.width", 250); print(json.dumps(info, indent=1)); print(R.round(3).to_string(index=False)); print(S.round(3).to_string(index=False))
