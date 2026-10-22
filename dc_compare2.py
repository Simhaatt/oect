"""Item 9: DC comparison of three static models, 10 starts each, on D1 (transfer curves, Fig. S6) and D3 groups A and B
(mean of forward and backward sweeps at 17 mV/s).
  Darbandy et al., IEEE J-EDS 13, 34-40 (2025): Eqs. (10), (15)-(18), (20)-(24), as in darbandy_cmp.py (8 parameters)
  Gonzalez et al., IEEE TED 71(11), 6983-6988 (2024): Eqs. (7)-(10) with lambda (6 parameters); written for V_D < 0,
      extended to V_D > 0 by exchanging source and drain: I_D(V_G, V_D) = -I_D(V_G - V_D, -V_D)
  C1s steady state (K branches): I_D = V_D/V_D0 * (g0 + sum g1_i a_i sigmoid((u - v_i)/w_i)), u = (V_G - V_D/2 - v_c)/v_r
Splits: D1 fit all four curves; fit |V_D| = 0.05 V, test 0.4 V. D3: fit all; fit |V_D| = 0.05, 0.10 V, test 0.15, 0.20 V."""
import os, numpy as np, pandas as pd, torch
import oect_lib as L
torch.set_default_dtype(torch.float64)
OUT = os.path.join(L.OUT_DIR, "dc2"); os.makedirs(OUT, exist_ok=True)
KB = int(os.environ.get("KB", "3")); NST = 10; kT = 0.0257
F = torch.nn.functional
def darbandy(p, vg, vd, ctx):
    K, a, V0, lR2, SSa, Kc, m, c = p
    R2 = torch.exp(lR2); ab = F.softplus(a) * kT + 1e-4; vch = vg / (1 + 1 / R2); A = V0 - vch
    Fn = lambda V: ab * F.softplus((A + V) / ab)
    Iab = K * (Fn(vd) - Fn(torch.zeros_like(vd))); Vt = m * vd + c; SS = (1 + F.softplus(SSa)) * np.log(10) * kT
    Isub = Kc * vd * torch.exp(-(vch - Vt) / (SS / np.log(10)))
    return 1 / (1 / Iab + 1 / Isub)
def _gonz_neg(p, vg, vd):
    gmo0, lam, Vgo, ldV, Vth, lbeta = p; dV = torch.exp(ldV); beta = torch.exp(lbeta); al = 0.567
    x = lambda v: (v - Vgo) / (al * dV)
    br = torch.sigmoid(-x(vg)) - torch.sigmoid(-x(Vth))                       # 1/(1+e^x(Vg)) - 1/(1+e^x(Vth))
    gmo = gmo0 * (1 - lam * vd)
    Isat = -4 * al * dV * gmo * F.relu(br)                                     # (8), zero above threshold
    Vdsat = beta * (vg - Vth)                                                  # (10), negative when on
    lin = Isat * (1 - ((vd - Vdsat) / torch.where(Vdsat.abs() < 1e-9, torch.full_like(Vdsat, -1e-9), Vdsat)) ** 2)   # (9)
    return torch.where(vd > Vdsat, lin, Isat)
def gonzalez(p, vg, vd, ctx):
    neg = vd <= 0
    return torch.where(neg, _gonz_neg(p, vg, torch.where(neg, vd, -vd)), -_gonz_neg(p, vg - vd, torch.where(neg, -vd, -vd)))
def c1s_static(p, vg, vd, ctx):
    vc, vr, vd0 = ctx; g0, g1a, v, lw = p[0], p[1:1 + KB], p[1 + KB:1 + 2 * KB], p[1 + 2 * KB:1 + 3 * KB]
    u = ((vg - 0.5 * vd) - vc) / vr
    return vd / vd0 * (g0 + (g1a * torch.sigmoid((u[..., None] - v) / torch.exp(lw))).sum(-1))
def p0_for(name, scale, ctx):
    if name.startswith("Darbandy"): return np.array([scale, 0.0, 0.4, 0.0, 0.0, scale * 0.1, -0.2, 0.3])
    if name.startswith("Gonz"): return np.array([scale, 0.1, 0.0, np.log(0.2), 0.7, np.log(0.5)])
    return np.r_[scale, [-0.5 * scale] * KB, np.linspace(-0.5, 0.5, KB), [np.log(0.5)] * KB]
MODELS = {"Darbandy et al. (2025)": darbandy, "Gonzalez et al. (2024)": gonzalez, f"C1s steady state (K={KB})": c1s_static}
def fit(fn, p0, curves, ctx, iters=3000):
    p = torch.tensor(p0, requires_grad=True); opt = torch.optim.Adam([p], lr=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    sc = max(np.abs(c[2]).max() for c in curves)
    for it in range(iters):
        opt.zero_grad(); l = 0
        for vd, vg, im in curves:
            y = torch.tensor(im) / sc; pr = fn(p, torch.tensor(vg), torch.full((len(vg),), vd), ctx) / sc
            l = l + ((pr - y) ** 2).mean() / y.var()
        if not torch.isfinite(l): return p.detach(), np.inf
        l.backward(); opt.step(); sch.step()
    return p.detach(), float(l)
def r2(y, q): return float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
# ---- data
D1 = [(c[0], c[1], c[2]) for c in L.transfer_targets(grid=np.round(np.arange(-0.6, 0.6001, 0.025), 4))]
def d3_curves(g):
    out = []
    for k, s in L.P3.items():
        if not (k.startswith(f"D3{g}") and k.endswith("_r17")): continue
        m = s["m"] > 0; vg, idd = s["vg"][m], s["id"][m]; dv = np.gradient(vg); grid = np.round(np.arange(-0.48, 0.081, 0.02), 3); sw = []
        for sel in (dv < 0, dv > 0):
            b = np.round(vg[sel] / 0.02) * 0.02; d = pd.DataFrame(dict(b=np.round(b, 3), i=idd[sel])).groupby("b").i.mean()
            sw.append(np.interp(grid, d.index.values, d.values))
        out.append((float(np.round(s["vd"].mean(), 2)), grid, 0.5 * (sw[0] + sw[1])))
    return sorted(out)
SETS = {"D1": (D1, (0.25, 0.25, 0.4), [("fit all curves", None), ("fit |Vd|=0.05 V, test 0.4 V", [0.05])])}
for g in "AB":
    cv = d3_curves(g); SETS[f"D3{g}"] = (cv, (-0.2, 0.3, 0.2), [("fit all curves", None), ("fit |Vd|=0.05,0.10 V, test 0.15,0.20 V", [0.05, 0.10])])
rows = []
for ds, (curves, ctx, splits) in SETS.items():
    scale = float(np.median([np.abs(c[2]).max() / max(abs(c[0]), 1e-3) for c in curves]))   # ~ conductance (A/V)
    for name, fn in MODELS.items():
        for split, trn in splits:
            tr = curves if trn is None else [c for c in curves if any(abs(abs(c[0]) - t) < 1e-6 for t in trn)]
            best = None; losses = []
            for st in range(NST):
                rng = np.random.default_rng(st); q0 = p0_for(name, scale, ctx); q0 = q0 + 0.3 * np.abs(q0 + 1e-3 * scale) * rng.standard_normal(len(q0)) * (st > 0)
                p, l = fit(fn, q0, tr, ctx); losses.append(l)
                if best is None or l < best[0]: best = (l, p)
            p = best[1]
            for c in curves:
                with torch.no_grad(): pr = fn(p, torch.tensor(c[1]), torch.full((len(c[1]),), c[0]), ctx).numpy()
                rows.append(dict(dataset=ds, model=name, split=split, vd=c[0], role="train" if (trn is None or any(abs(abs(c[0]) - t) < 1e-6 for t in trn)) else "test",
                                 R2=r2(c[2], pr), NRMSE_pct=100 * np.sqrt(np.mean((pr - c[2]) ** 2)) / np.ptp(c[2]), n_params=len(p),
                                 best_loss=best[0], median_loss=float(np.median(losses)), n_starts=NST))
            print(ds, name, split, f"best {best[0]:.4f} median {np.median(losses):.4f}", flush=True)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, f"dc_compare_k{KB}.csv"), index=False)
pd.set_option("display.width", 220)
print(D.groupby(["dataset", "model", "split", "role"])[["R2", "NRMSE_pct"]].mean().round(3).to_string())
