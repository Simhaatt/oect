"""DC comparison with the charge-based OECT model of Darbandy et al. (IEEE J-EDS 13, 34-40, 2025) on the D1 transfer curves.
Both models are fitted to the static curves only (forward/backward mean, 0-0.6 V); test: fit at |Vd| = 0.05 V, predict |Vd| = 0.4 V."""
import os, json, numpy as np, pandas as pd, torch
import oect_lib as L
torch.set_default_dtype(torch.float64)
OUT = os.path.join(L.OUT_DIR, "darbandy"); os.makedirs(OUT, exist_ok=True)
CUR = L.transfer_targets(grid=np.round(np.arange(-0.6, 0.6001, 0.025), 4))   # full measured range of the S6 curves
kT = 0.0257
def darbandy(p, vg, vd):
    """Eqs. (10), (15)-(18), (20)-(24) of Darbandy et al., written for a depletion-mode p-type channel
    (hole density falls as the gate-channel voltage rises). V(x) runs from 0 (source) to Vd."""
    K, a, V0, lR2, SSa, Kc, m, c = p
    R2 = torch.exp(lR2); ab = torch.nn.functional.softplus(a) * kT + 1e-4
    vch = vg / (1 + 1 / R2)                                       # Eq. (16)
    A = V0 - vch                                                  # hole density P0/(1+exp(-(A + V(x))/ab)) along the channel
    # closed-form integral of 1/(1+exp(-(A+V)/ab)) dV from 0 to vd
    F = lambda V: ab * torch.nn.functional.softplus((A + V) / ab)
    Iabove = K * (F(vd) - F(torch.zeros_like(vd)))
    Vt = m * vd + c                                               # Eq. (23), EEC
    SS = (1 + torch.nn.functional.softplus(SSa)) * np.log(10) * kT
    Isub = Kc * vd * torch.exp(-(vch - Vt) / (SS / np.log(10)))  # Eq. (22)
    return 1 / (1 / Iabove + 1 / Isub)                            # Eq. (24); same sign as vd for both terms
def c1s_static(p, vg, vd):
    """Steady state of C1s: Id = Vd/VD0 * (g0 + sum g1_i * a_i * sigmoid((u - v_i)/w_i)), u = (Vg - Vd/2 - vc)/vr."""
    g0, g1a, v, lw = p[0], p[1:5], p[5:9], p[9:13]
    u = ((vg - 0.5 * vd) - 0.25) / 0.25
    return vd / 0.4 * (g0 + (g1a * torch.sigmoid((u[..., None] - v) / torch.exp(lw))).sum(-1))
def fit(fn, p0, curves, iters=4000):
    p = torch.tensor(p0, requires_grad=True); opt = torch.optim.Adam([p], lr=1e-2)
    for it in range(iters):
        opt.zero_grad(); l = 0
        for vd, vg, im, *_ in curves:
            y = torch.tensor(im) * 1e3; pr = fn(p, torch.tensor(vg), torch.full_like(torch.tensor(vg), vd)) * 1e3
            l = l + ((pr - y) ** 2).mean() / y.var()
        l.backward(); opt.step()
    return p.detach()
def r2(y, q): return float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
rows = []
P0 = {"Darbandy et al.": (darbandy, [1e-2 * 1e3, 0.0, 0.4, 0.0, 0.0, 1e-3, -0.2, 0.3]), "C1s steady state": (c1s_static, [1.0] + [-0.5] * 4 + [-0.5, 0.0, 0.5, 1.0] + [np.log(0.5)] * 4)}
for name, (fn, p0) in P0.items():
    for split, trn in [("fit all curves", [0.05, 0.4]), ("fit |Vd|=0.05 V, test 0.4 V", [0.05])]:
        tr = [c for c in CUR if abs(abs(c[0]) - trn[0]) < 1e-6 or (len(trn) > 1 and abs(abs(c[0]) - trn[1]) < 1e-6)]
        if name == "Darbandy et al.":
            p0s = np.array(p0, float); p0s[0] = 1e-3   # K in A/V (mA scale handled in loss)
        else: p0s = np.array(p0, float) * np.r_[1e-3, [1e-3] * 4, [1] * 8]
        best = None
        for seed in range(5):                           # a few random restarts
            rng = np.random.default_rng(seed); q0 = p0s * (1 + 0.3 * rng.standard_normal(len(p0s)))
            p = fit(fn, q0, tr)
            loss = sum(((fn(p, torch.tensor(c[1]), torch.full((len(c[1]),), c[0])).numpy() - c[2]) ** 2).mean() / c[2].var() for c in tr)
            if best is None or loss < best[0]: best = (loss, p)
        p = best[1]
        for c in CUR:
            pr = fn(p, torch.tensor(c[1]), torch.full((len(c[1]),), c[0])).numpy()
            rows.append(dict(model=name, split=split, vd=c[0], role="train" if any(abs(abs(c[0]) - t) < 1e-6 for t in trn) else "test",
                             R2=r2(c[2], pr), NRMSE_pct=100 * np.sqrt(np.mean((pr - c[2]) ** 2)) / np.ptp(c[2]), n_params=len(p)))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "darbandy_vs_c1s_dc.csv"), index=False)
pd.set_option("display.width", 200); print(D.groupby(["model", "split", "role"])[["R2", "NRMSE_pct"]].agg(["mean", "min", "max"]).round(3).to_string())
