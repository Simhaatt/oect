"""Staged parameter extraction and identifiability for the symmetric compact models (C1s, C2s) on D1."""
import os, sys, time, pickle, json, numpy as np, pandas as pd, torch
import oect_lib as L
OUT = os.path.join(L.OUT_DIR, os.environ.get("EX_DIR", "extract")); os.makedirs(OUT, exist_ok=True)
NAMES = {"C1s": "Compact closed-form sym (C1s)", "C1r": "Compact closed-form reduced (C1r)", "C2s": "Compact Bernards sym (C2s)"}
if os.environ.get("EX_FULL"): NAMES = {"C1s": os.environ["EX_FULL"], "C1r": os.environ["EX_RED"]}
STATIC = {"compact": ["cm_a", "cm_b", "cm_v", "cm_lw", "g0", "g1"], "bh-compact": ["q_amp", "q_u0", "q_lw", "q_phi", "g0", "g1", "g2"]}
sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE); b = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc)
tb = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1)
# steady levels at the end of each step (last 10% of each segment, measured), as extra static targets
def end_levels():
    rows = []
    for i, t in enumerate(L.D1_IDS):
        s = L.SEQ[t]; tt = s["t0"]
        for lo, hi, vg in [(4.5, 5.0, 0.3), (9.5, 10.0, 0.5)]:
            mm = (tt >= lo) & (tt < hi); rows.append((vg, float(s["vd"].mean()), float(s["id"][mm].mean())))
    return rows
EL = end_levels()
def end_batch(model):
    vg = np.array([r[0] for r in EL]); vd = np.array([r[1] for r in EL]); idm = np.array([r[2] for r in EL])
    curves = [(vd[i], np.array([vg[i]]), np.array([idm[i]]), None, None) for i in range(len(EL))]
    bb = L.make_transfer_batch(curves, sc, hold_T=1); return bb
eb = end_batch(None)
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
def score(m):
    pid, pig = L.predict(m, b, sc); out = {}
    for q, P in (("id", pid), ("ig", pig)):
        out["R2_" + q] = float(np.mean([r2(L.SEQ[t][q], P[i][: len(L.SEQ[t]["dt"])]) for i, t in enumerate(L.D1_IDS)]))
    return out
def fit(m, params, loss, epochs, lr):
    opt = torch.optim.Adam(params, lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad(); l = loss(); l.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
    return float(l.item())
rows = []; ident = {}
joint = {}
def reduce_c1(ms):
    """Exact map of a fitted C1s onto the reduced parameter set (C_i = 1, b_i = 0): a' = C a, g1' = g1 / C, g0' = g0 + sum g1 b."""
    mr = L.MODELS[NAMES["C1r"]](); sd = {k: v.clone() for k, v in ms.state_dict().items()}; C = sd["log_C"].exp()
    sd["cm_a"] = sd["cm_a"] * C; sd["g0"] = sd["g0"] + (sd["g1"] * sd["cm_b"]).sum(); sd["g1"] = sd["g1"] / C
    sd["cm_b"] = torch.zeros_like(sd["cm_b"]); sd["log_C"] = torch.zeros_like(sd["log_C"]); mr.load_state_dict(sd); return mr
for tag, name in NAMES.items():
    # ---- joint fit (reference): all parameters, transients + transfer-curve shape
    t0 = time.time()
    if tag == "C1r":                               # C1s optimum written in the reduced (identifiable) parameters
        mj = reduce_c1(joint["C1s"])
        with torch.no_grad():
            o1, o2 = joint["C1s"](b), mj(b); print("reduced-map max |diff| id, ig:", float((o1["id"] - o2["id"]).abs().max()), float((o1["ig"] - o2["ig"]).abs().max()))
    else:
        L.set_seed(0); mj = L.MODELS[name](); L.train(mj, b, 600, lr=1e-2, tb=tb, tr_w=1.0)
    joint[tag] = mj; tj = time.time() - t0
    rows.append(dict(model=tag, procedure="joint fit", stage="all", seconds=tj, **score(mj)))
    # ---- staged extraction (not for C1r, which is the same model class as C1s)
    if tag != "C1r":
        L.set_seed(0); m = L.MODELS[name](); P = dict(m.named_parameters()); st = [P[k] for k in STATIC[m.kind] if P[k].requires_grad]
        FREEZE = {"compact": ["cm_v", "cm_lw", "g0"], "bh-compact": ["q_u0", "q_lw", "g0"]}[m.kind]   # shape of the steady state, kept from stage A
        dyn = [p for k, p in P.items() if k not in FREEZE and p.requires_grad]
        frz = [P[k] for k in FREEZE if P[k].requires_grad]
        def static_loss():
            o = L.transfer_loss(m, tb); pe = m(eb["batch"])["id"][:, -1]; te = eb["target"][:, 0]
            return o + ((pe - te) ** 2).mean() / te.var()
        t0 = time.time(); fit(m, st, static_loss, 400, 2e-2); ta = time.time() - t0
        with torch.no_grad():
            pe = m(eb["batch"])["id"][:, -1].numpy() * sc.id_s; te = eb["target"][:, 0].numpy() * sc.id_s
        rows.append(dict(model=tag, procedure="staged", stage="A: steady state (transfer curves + step end levels)", seconds=ta,
                         steady_R2=r2(te, pe), steady_NRMSE_pct=float(100 * np.sqrt(np.mean((pe - te) ** 2)) / np.ptp(te))))
        for p in frz: p.requires_grad_(False)
        t0 = time.time(); L.train(m, b, 400, lr=1e-2, params=dyn); tbb = time.time() - t0
        rows.append(dict(model=tag, procedure="staged", stage="B: dynamics on transients (steady-state shape frozen)", seconds=tbb, **score(m)))
        for p in frz: p.requires_grad_(True)
        t0 = time.time(); L.train(m, b, 100, lr=3e-3, tb=tb, tr_w=1.0); tc = time.time() - t0
        rows.append(dict(model=tag, procedure="staged", stage="C: short joint polish", seconds=tc, **score(m)))
    # ---- identifiability at the joint optimum (Gauss-Newton Fisher matrix on the normalised residuals)
    m = mj; names, plist = zip(*[(k, p) for k, p in m.named_parameters() if p.requires_grad])
    def resid():
        out = m(b); msk = b["mask"] > 0
        r = [((out["id"] - b["id_n"]) * torch.sqrt(b["w_id"])[:, None])[msk], ((out["ig"] - b["ig_n"]) * torch.sqrt(b["w_ig"])[:, None])[msk]]
        return torch.cat(r)
    r0 = resid(); n = r0.numel(); J = []
    for i in range(n):
        g = torch.autograd.grad(r0[i], plist, retain_graph=True, allow_unused=True)
        J.append(torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, plist)]))
    J = torch.stack(J).detach().numpy().astype(float)
    flat = np.concatenate([p.detach().numpy().reshape(-1) for p in plist]); lab = [f"{k}[{j}]" if p.numel() > 1 else k for k, p in zip(names, plist) for j in range(p.numel())]
    used = np.abs(J).max(0) > 0; J, flat, lab = J[:, used], flat[used], [l_ for l_, u_ in zip(lab, used) if u_]
    islog = np.array([l_.split("[")[0] in ("log_C", "cm_lw", "cm_c", "q_lw", "log_kdl", "q_phi") for l_ in lab])   # log-scale: SE is already relative
    s2 = float((r0.detach().numpy() ** 2).sum() / max(n - len(flat), 1))
    F = J.T @ J; ev = np.linalg.eigvalsh(F); Fi = np.linalg.pinv(F, rcond=1e-12); se = np.sqrt(np.maximum(np.diag(Fi) * s2, 0))
    rel = np.where(islog, se, se / np.maximum(np.abs(flat), 1e-6))
    corr = Fi / np.sqrt(np.outer(np.diag(Fi), np.diag(Fi)) + 1e-300)
    iu = np.triu_indices(len(flat), 1); strong = [(lab[i], lab[j], round(float(corr[i, j]), 3)) for i, j in zip(*iu) if abs(corr[i, j]) > 0.95]
    ident[tag] = dict(n_params=len(flat), n_residuals=n, eig_min=float(ev.min()), eig_max=float(ev.max()), cond=float(ev.max() / max(ev.min(), 1e-300)),
                      n_eig_above_1em6=int((ev > 1e-6 * ev.max()).sum()), n_eig_above_1em3=int((ev > 1e-3 * ev.max()).sum()),
                      n_rel_se_below_10pct=int((rel < 0.10).sum()), n_rel_se_above_100pct=int((rel > 1.0).sum()),
                      params=[dict(name=l_, value=float(v), se=float(e), rel_se=float(r_)) for l_, v, e, r_ in zip(lab, flat, se, rel)], strong_correlations=strong[:30])
    torch.save(mj.state_dict(), os.path.join(OUT, f"{tag}_joint.pt"))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "staged_extraction.csv"), index=False)
json.dump(ident, open(os.path.join(OUT, "identifiability.json"), "w"), indent=1)
pd.set_option("display.width", 220); print(R.round(4).to_string())
for t, d in ident.items():
    print(t, {k: v for k, v in d.items() if k not in ("params", "strong_correlations")}); print("  strong corr:", d["strong_correlations"][:12])
    print(pd.DataFrame(d["params"]).round(4).to_string())
