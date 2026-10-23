"""Steady-state output conductance of a fitted compact model on V_G in [-0.3, 0.8] V, |V_D| <= 0.4 V (rule 3 of FREEZE v4)."""
import sys, torch, numpy as np, oect_lib as L
def gds_min(m, sc):
    vg = torch.linspace(-0.3, 0.8, 221, dtype=torch.float64); vd = torch.linspace(-0.4, 0.4, 161, dtype=torch.float64)
    VG, VD = torch.meshgrid(vg, vd, indexing="ij"); VD = VD.clone().requires_grad_(True)
    m = m.double(); u = (VG - sc.vg_c) / sc.vg_r - m.alpha * VD / sc.vg_r
    s = m.s_eq(u, torch.zeros_like(u)); C = m.cm_a if m.norm else m.log_C.exp()
    G = m.g0 + (m.g1[0] * (C * s).sum(-1) if m.tied_g else (m.g1 * s).sum(-1))
    I = sc.id_s * (VD / sc.vd_s) * G
    g, = torch.autograd.grad(I.sum(), VD); i = int(torch.argmin(g)); m.float()
    return float(g.min()), float(g.max()), float(VG.flatten()[i]), float(VD.detach().flatten()[i])
if __name__ == "__main__":
    name, path = sys.argv[1], sys.argv[2]
    sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE); m = L.MODELS[name](); m.load_state_dict(torch.load(path))
    print(name, "g_ds min %.4g S max %.4g S at V_G %.3f V_D %.3f" % gds_min(m, sc))
