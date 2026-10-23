"""Gummel symmetry test in float64 with autograd: V_D = +Vx, V_S = -Vx, V_G fixed; derivatives of I_x up to third order."""
import os, pickle, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L
OUT = os.path.join(L.OUT_DIR, os.environ.get("SPDIR", "spice2")); os.makedirs(OUT, exist_ok=True)
MOD = {"C1": ("Compact closed-form 4b Veff (C1)", "interpC1"), "C1s": ("Compact closed-form sym (C1s)", "interpC1sT"), "C2s": ("Compact Bernards sym (C2s)", "interpC2sT"), "C1sK3": ("Compact closed-form sym K3 (C1s)", "interp_c1sk3T"), "C1sK3s": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sT"), "C1sK3sN": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sNT"), "C1sK3sP": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sPT")}
if os.environ.get('MODS'): MOD = {k: v for k, v in MOD.items() if k in os.environ['MODS'].split(',')}
torch.set_default_dtype(torch.float64)
def load(name, st):
    m = L.MODELS[name](); sd = torch.load(os.path.join(L.OUT_DIR, st, "models", "main_all_s0.pt")); m.load_state_dict({k: v.double() for k, v in sd.items()}); m = m.double().eval()
    return m, pickle.load(open(os.path.join(L.OUT_DIR, st, "scaler.pkl"), "rb"))
def Ix(m, sc, vg, vx):
    vgs = vg + vx; vds = 2 * vx
    vgn = ((vgs - sc.vg_c) / sc.vg_r).reshape(-1, 1); vd = vds.reshape(-1, 1)
    b = dict(vgn=vgn, vdn=vd / sc.vd_r, vd=vd, dt=torch.full_like(vd, 1e-3), vg_init_n=vgn[:, 0], vg_r=torch.tensor(sc.vg_r), vd_s=torch.tensor(getattr(sc, "vd_s", 1.0)))
    return m(b)["id"][:, 0] * sc.id_s
rows, curves = [], {}
for tag, (name, st) in MOD.items():
    if not os.path.exists(os.path.join(L.OUT_DIR, st, "models", "main_all_s0.pt")): continue
    m, sc = load(name, st)
    for vg in [0.1, 0.3, 0.5]:
        vx = torch.linspace(-0.1, 0.1, 401, requires_grad=True); I = Ix(m, sc, torch.tensor(vg), vx)
        d = [I]
        for k in range(3): d.append(torch.autograd.grad(d[-1].sum(), vx, create_graph=True)[0])
        D = [x.detach().numpy() for x in d]; v = vx.detach().numpy()
        odd = np.max(np.abs(D[0] + D[0][::-1])) / np.max(np.abs(D[0]))
        even1 = np.max(np.abs(D[1] - D[1][::-1])) / np.max(np.abs(D[1]))           # dI/dVx should be even
        i0 = 200
        rows.append(dict(model=tag, vg=vg, alpha=float(m.alpha), I_odd_err_pct=100 * odd, dI_even_err_pct=100 * even1,
                         d2I_at0_over_d1=float(D[2][i0] * 0.1 / D[1][i0]), d3I_finite=bool(np.isfinite(D[3]).all())))
        curves[(tag, vg)] = (v, D)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "gst_autograd.csv"), index=False); print(T.round(5).to_string())
pickle.dump(curves, open(os.path.join(OUT, "gst_curves.pkl"), "wb"))
