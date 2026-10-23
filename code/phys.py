"""Item 3: the final compact model (C1s, K branches) in physical units, and the extracted mu, C*, [mu C*].
Model quantities (steady state, all exact functions of the fitted parameters):
  Q(V)  = ig_s * sum_i C_i s_eq,i(u)              ionic charge stored (C)   -> dQ/dV_G
  G(V)  = id_s/vd_s * (g0 + sum_i g1_i s_eq,i(u))  channel conductance (S)  -> dG/dV_G
  [mu C*] = |dG/dV_G| * L / (W d)                   (linear regime, small V_D)
  C*      = |dQ/dV_G| / (A_active d)                (A_active: area of polymer under the electrolyte)
  mu      = L^2 |dG/dV_G| / |dQ/dV_G| * A_active/A_ch   (needs L only; same definition as Kim et al. 2024)
The physical-parameter version (PhysC1s) holds per-branch charge capacities (C), midpoints and widths (V), time constants (s),
per-branch mobilities (cm^2/Vs), G0 (S) and leakage (A); it reproduces the fitted model exactly and is refitted to check that
the optimum does not move.  python phys.py"""
import os, json, pickle, copy, numpy as np, pandas as pd, torch, torch.nn as nn
import oect_lib as L
OUT = os.path.join(L.OUT_DIR, "phys"); os.makedirs(OUT, exist_ok=True)
NAME = os.environ.get("FINAL", "Compact closed-form sym K3 (C1s)"); TAG = os.environ.get("FTAG", "c1sk3")
GEOM = {   # cm; None = not reported in the source paper
    "D1": dict(L=50e-4, W=0.1, d=200e-7, Lc=0.0, src="Zhang & Bisquert 2025 (open copy, Zenodo 18323917): L = 50 um, W = 1 mm, d = 200 nm; polymer overlap on the contacts not stated, taken as 0"),
    "D2": dict(L=20e-4, W=100e-4, d=36.12e-7, Lc=100e-4, src="Kim et al. 2024, MATLAB source in the Zenodo deposit"),
    "D3": dict(L=50e-4, W=3.0, d=None, Lc=0.0, src="Bisquert, Ilyassov, Tessler 2024: Ossila S161, 30 mm x 50 um; thickness not reported"),
}
def steady(m, sc, vg, vd):
    """dQ/dV_G and dG/dV_G (and Q, G) at gate voltages vg (V), drain bias vd (V), from the fitted parameters."""
    vg = torch.tensor(np.asarray(vg, np.float64)); u = ((vg - sc.vg_c) / sc.vg_r) - float(m.alpha) * vd / sc.vg_r
    a, b, v, w = (getattr(m, k).detach().double() for k in ("cm_a", "cm_b", "cm_v", "cm_lw")); w = w.exp()
    C = m.log_C.detach().double().exp(); g1 = m.g1.detach().double(); g0 = float(m.g0)
    z = torch.sigmoid((u[:, None] - v) / w); s = b + a * z; ds = a * z * (1 - z) / w / sc.vg_r
    if m.tied_g: g1 = g1[0] * C
    Q = sc.ig_s * (C * s).sum(1); dQ = sc.ig_s * (C * ds).sum(1)
    G = sc.id_s / sc.vd_s * (g0 + (g1 * s).sum(1)); dG = sc.id_s / sc.vd_s * (g1 * ds).sum(1)
    return Q.numpy(), dQ.numpy(), G.numpy(), dG.numpy()
def extract(m, sc, vg, vd, geo):
    Q, dQ, G, dG = steady(m, sc, vg, vd); g = geo
    r = dict(vg=vg, G=G, dGdV=dG, dQdV=dQ, Q=Q, mu_over_L2=np.abs(dG) / np.maximum(np.abs(dQ), 1e-30))
    if g["L"]:
        Aact = (g["L"] + 2 * g["Lc"]) * g["W"]; Ach = g["L"] * g["W"]
        r["mu"] = g["L"] ** 2 * r["mu_over_L2"] * Aact / Ach
        r["Cd"] = np.abs(dQ) / Aact                                   # areal capacitance C* d (F/cm^2), needs W, L only
        if g["d"]: r["Cstar"] = r["Cd"] / g["d"]; r["muC"] = np.abs(dG) * g["L"] / (g["W"] * g["d"])
        else: r["muC_d"] = np.abs(dG) * g["L"] / g["W"]                # [mu C*] d (F/V/s)
    return pd.DataFrame(r)

class PhysC1s(nn.Module):
    """Same equations as HybridODE 'compact' (alpha = 1/2), parameters in physical units, stored relative to reference
    magnitudes so Adam works on O(1) numbers. Branch charge Q_i in C; conductance slope per branch as a mobility."""
    def __init__(self, m, sc, geo):
        super().__init__(); self.sc, self.geo = sc, geo; K = m.ns; self.sym = getattr(m, 'sym_share', False); d = lambda x: x.detach().double().clone()
        C = d(m.log_C).exp(); self.Aratio = 1.0
        Lcm = geo["L"] if geo["L"] else 1.0                              # without L, "mobility" is reported per cm^2 of L^2
        if geo["L"]: self.Aratio = (geo["L"] + 2 * geo["Lc"]) * geo["W"] / (geo["L"] * geo["W"])
        P = dict(dQ=sc.ig_s * C * d(m.cm_a), Qoff=sc.ig_s * C * d(m.cm_b), V=sc.vg_c + sc.vg_r * d(m.cm_v), W=sc.vg_r * d(m.cm_lw).exp(),
                 lntau=d(m.cm_c) + d(m.cm_d) * (-sc.vg_c / sc.vg_r), dlntau=d(m.cm_d) / sc.vg_r,
                 mu=Lcm ** 2 * (sc.id_s / sc.vd_s) * d(m.g1) / (sc.ig_s * C) * self.Aratio, G0=torch.tensor(sc.id_s / sc.vd_s * float(m.g0)),
                 f0=d(m.f_logit), f1=d(m.f_vd), I0=torch.tensor(sc.ig_s * float(m.leak[0])), I1=torch.tensor(sc.ig_s * float(m.leak[1]) / sc.vg_r))
        P["I0"] = P["I0"] - P["I1"] * sc.vg_c                            # leakage = I0 + I1 * V_eff
        self.ref = {k: (v.abs().mean().clamp(min=1e-12) if v.numel() > 1 else v.abs().clamp(min=1e-12)) for k, v in P.items()}
        for k in ("lntau", "dlntau", "f0", "f1", "V"): self.ref[k] = torch.tensor(1.0, dtype=torch.float64)
        self.p = nn.ParameterDict({k: nn.Parameter((v / self.ref[k]).double()) for k, v in P.items()}); self.Lcm = Lcm
    def get(self, k): return self.p[k] * self.ref[k]
    def forward(self, bt):
        sc = self.sc; vg = bt["vg"].double(); vd = bt["vd"].double(); dt = bt["dt"].double()
        ve = vg - 0.5 * vd; ve0 = bt["vg_init"].double() - 0.5 * vd[:, 0]
        dQ, Qo, V, W = self.get("dQ"), self.get("Qoff"), self.get("V"), self.get("W")
        qeq = lambda x: Qo + dQ * torch.sigmoid((x.unsqueeze(-1) - V) / W)
        k = torch.exp(-(self.get("lntau") + self.get("dlntau") * ve.unsqueeze(-1)))
        q = qeq(ve0); Qe = qeq(ve); qs = [q]
        for t in range(dt.shape[1]):
            q = Qe[:, t] + (q - Qe[:, t]) * torch.exp(-k[:, t] * dt[:, t:t + 1]); qs.append(q)
        S = torch.stack(qs, 1); ich = (S[:, 1:] - S[:, :-1]).sum(-1) / dt; qbar = 0.5 * (S[:, 1:] + S[:, :-1])
        slope = self.get("mu") / self.Lcm ** 2 / self.Aratio            # dG/dQ_i (S/C)
        G = self.get("G0") + (slope * qbar).sum(-1)
        f = torch.sigmoid(self.get("f0") + self.get("f1") * vd / L.VD_REF)
        ig = ich + self.get("I0") + self.get("I1") * ve; share = torch.sigmoid(self.get("f1") * vd / L.VD_REF) if self.sym else (sc.id_s / sc.ig_s) * f
        idd = vd * G - share * ich   # physical drain share
        return dict(ig=(ig / sc.ig_s).float(), id=(idd / sc.id_s).float())

def check_and_refit(m, sc, b, geo, label, tb=None):
    """phys model == fitted model? then 200 more epochs in physical parameters: does the loss move?"""
    pm = PhysC1s(m, sc, geo)
    with torch.no_grad():
        o1, o2 = m(b), pm(b); d_id = float((o1["id"] - o2["id"]).abs().max()); d_ig = float((o1["ig"] - o2["ig"]).abs().max())
        l1 = float(L.loss_fn(o1, b)[0] + (L.transfer_loss(m, tb) if tb is not None else 0))
    opt = torch.optim.Adam(pm.parameters(), lr=1e-3)
    for ep in range(200):
        opt.zero_grad(); o = pm(b); l = L.loss_fn(o, b)[0]; l.backward(); opt.step()
    l2 = float(L.loss_fn(pm(b), b)[0])
    l1t = float(L.loss_fn(o1, b)[0])
    return dict(dataset=label, max_abs_diff_id_scaled=d_id, max_abs_diff_ig_scaled=d_ig, loss_fitted=l1t, loss_after_phys_refit=l2,
                rel_change=(l2 - l1t) / l1t), pm
def phys_table(pm, geo):
    rows = []
    for i in range(pm.p["dQ"].numel()):
        g = lambda k: float(pm.get(k)[i])
        r = dict(branch=i, dQ_C=g("dQ"), V_mid_V=g("V"), W_V=g("W"), tau_s_at_0V=float(np.exp(g("lntau"))), dlntau_per_V=g("dlntau"))
        r["mu_cm2_Vs" if geo["L"] else "mu_over_L2_per_Vs"] = g("mu") if geo["L"] else g("mu")
        if geo["L"]:
            Aact = (geo["L"] + 2 * geo["Lc"]) * geo["W"]; r["Cd_peak_F_cm2"] = abs(g("dQ")) / (4 * g("W")) / Aact
            if geo["d"]: r["Cstar_peak_F_cm3"] = r["Cd_peak_F_cm2"] / geo["d"]
        rows.append(r)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    res = []; curves = {}
    # ---- D1: fit on all six records with the transfer-curve shape (interp stage)
    sc1 = pickle.load(open(os.path.join(L.OUT_DIR, f"interp_{TAG}T", "scaler.pkl"), "rb")); m = L.MODELS[NAME](); m.load_state_dict(torch.load(os.path.join(L.OUT_DIR, f"interp_{TAG}T", "models", "main_all_s0.pt")))
    b1 = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc1); tb1 = L.make_transfer_batch(L.transfer_targets(), sc1, hold_T=1)
    r, pm = check_and_refit(m, sc1, b1, GEOM["D1"], "D1", tb1); res.append(r); phys_table(pm, GEOM["D1"]).assign(dataset="D1").to_csv(os.path.join(OUT, f"{TAG}_D1_branches.csv"), index=False)
    curves["D1"] = extract(m, sc1, np.round(np.arange(0.0, 0.601, 0.01), 3), -0.05, GEOM["D1"])
    # ---- D2: D1-pretrained model fine-tuned on cycle 1 (L2)
    sc2 = pickle.load(open(os.path.join(L.OUT_DIR, f"d2_{TAG}", "scaler.pkl"), "rb")); m2 = L.MODELS[NAME](); m2.load_state_dict(torch.load(os.path.join(L.OUT_DIR, f"d2_{TAG}", "models", "L2_full_fine-tune_s0.pt")))
    d2 = L.resample_uniform(L.get_traj("D2_sweep"), 0.002); ws = []
    for t0 in np.arange(0, 200, 2.0):
        mm = (d2["t0"] >= t0) & (d2["t0"] < t0 + 2); w = {k: v[mm] for k, v in d2.items()}; w["vg_init"] = float(w["vg"][0]); ws.append(w)
    b2 = L.make_batch(ws, sc2, mask_from=250, per_seq_weight=False)
    r, pm2 = check_and_refit(m2, sc2, b2, GEOM["D2"], "D2"); res.append(r); phys_table(pm2, GEOM["D2"]).assign(dataset="D2").to_csv(os.path.join(OUT, f"{TAG}_D2_branches.csv"), index=False)
    curves["D2"] = extract(m2, sc2, np.round(np.arange(-0.6, 0.401, 0.01), 3), 0.0102, GEOM["D2"])
    # ---- D3: drain-bias split models (groups A, B: trained on |V_D| = 0.05, 0.10 V at 17 mV/s)
    for g in "AB":
        p = os.path.join(L.OUT_DIR, f"p3vd_{TAG}", "models", f"{NAME}_{g}_s0.pt".replace(" ", "_").replace("/", "-"))
        sc3 = pickle.load(open(os.path.join(L.OUT_DIR, f"p3vd_{TAG}", "models", f"{g}_scaler.pkl"), "rb")); m3 = L.MODELS[NAME](); m3.load_state_dict(torch.load(p))
        trn = [k for k in L.P3 if k.startswith(f"D3{g}") and ("0.05" in k or "0.10" in k)]; b3 = L.make_batch([L.P3[t] for t in trn], sc3)
        r, pm3 = check_and_refit(m3, sc3, b3, GEOM["D3"], f"D3{g}"); res.append(r); phys_table(pm3, GEOM["D3"]).assign(dataset=f"D3{g}").to_csv(os.path.join(OUT, f"{TAG}_D3{g}_branches.csv"), index=False)
        vd = -0.05 if g == "A" else 0.05
        curves[f"D3{g}"] = extract(m3, sc3, np.round(np.arange(-0.5, 0.101, 0.01), 3), vd, GEOM["D3"])
    R = pd.DataFrame(res); R.to_csv(os.path.join(OUT, f"{TAG}_reparam_check.csv"), index=False); print(R.to_string())
    for k, c in curves.items(): c.to_csv(os.path.join(OUT, f"{TAG}_{k}_steady.csv"), index=False)
    # ---- D2 comparison with the authors' own extraction on the same device
    K = pd.read_csv(os.path.join(OUT, "kim_D2_reference.csv")); c = curves["D2"].merge(K, left_on=np.round(curves["D2"].vg, 2), right_on=np.round(K.vbin, 2), suffixes=("_model", "_kim"))
    c.to_csv(os.path.join(OUT, f"{TAG}_D2_vs_kim.csv"), index=False)
    for v in (-0.6, -0.5, -0.4, -0.3):
        row = c[np.isclose(c.vg, v)]
        if len(row): print(f"D2 V_G={v:+.1f}: mu model {row.mu_model.iloc[0]:.3g} vs Kim {row.mu_kim.iloc[0]:.3g}; C* model {row.Cstar.iloc[0]:.3g} vs {row.Cvol.iloc[0]:.3g}; muC* {row.muC.iloc[0]:.3g} vs {row.uC.iloc[0]:.3g}")
