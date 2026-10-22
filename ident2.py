"""Item 4: profile-likelihood identifiability of a compact model on D1 (all six records + transfer-curve shape).
python ident2.py "<model name>" <tag>
Reference fit: joint fit as in extract_ident.py (600 epochs, lr 1e-2, transfer weight 1).
Objective: J = n*R*(L_transients + L_T), the fitting loss scaled so that its transient part is the sum of squared
normalised residuals (n = 168 bins per record, R = 6 records). 95% threshold: dJ = 3.84 * s2, s2 = SSR_min/(N - p).
Each profile point: parameter fixed, all others refitted from the neighbouring solution (Adam, 150 epochs, lr 3e-3, cosine)."""
import os, sys, json, time, copy, numpy as np, torch
import oect_lib as L, rev_common as R
name, tag = sys.argv[1], sys.argv[2]
OUT = os.path.join(L.OUT_DIR, "ident2"); os.makedirs(OUT, exist_ok=True)
sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE); b = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc)
tb = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1)
nR, nT = b["mask"].shape; NB = int(b["mask"].sum().item())
SKIP = {"log_kref", "res_scale"}
def lossparts(m):
    out = m(b); _, lid, lig = L.loss_fn(out, b); lt = L.transfer_loss(m, tb)
    l = L.loss_fn(out, b)[0]; return l, lt
def obj(m):
    l, lt = lossparts(m); return (l + lt) * NB          # NB/R per record x R records = NB
ref_p = os.path.join(OUT, f"{tag}_ref.pt")
L.set_seed(0); m0 = L.MODELS[name]()
REF_FULL = os.environ.get("REF_FULL")       # fit this (full C1s) model and map it exactly onto the reduced parameters of `name`
if os.path.exists(ref_p): m0.load_state_dict(torch.load(ref_p))
elif REF_FULL:
    L.set_seed(0); mf = L.MODELS[REF_FULL](); L.train(mf, b, 600, lr=1e-2, tb=tb, tr_w=1.0)
    torch.save(mf.state_dict(), os.path.join(OUT, f"{tag}_full_ref.pt"))
    sd = {k: v.clone() for k, v in mf.state_dict().items()}; C = sd["log_C"].exp()
    sd["cm_a"] = sd["cm_a"] * C; sd["g0"] = sd["g0"] + (sd["g1"] * sd["cm_b"]).sum(); sd["g1"] = sd["g1"] / C
    sd["cm_b"] = torch.zeros_like(sd["cm_b"]); sd["log_C"] = torch.zeros_like(sd["log_C"]); m0.load_state_dict(sd)
    with torch.no_grad(): o1, o2 = mf(b), m0(b)
    print("reduced map max |diff| id ig:", float((o1["id"] - o2["id"]).abs().max()), float((o1["ig"] - o2["ig"]).abs().max()))
    torch.save(m0.state_dict(), ref_p)
else: L.train(m0, b, 600, lr=1e-2, tb=tb, tr_w=1.0); torch.save(m0.state_dict(), ref_p)
pol_p = os.path.join(OUT, f"{tag}_ref_polished.pt")
if os.path.exists(pol_p): m0.load_state_dict(torch.load(pol_p))
else:   # the fixed-epoch fit is not fully converged; polish it so the profile starts at an optimum
    fr = [q for kk, q in m0.named_parameters() if q.requires_grad and kk not in SKIP]
    J_before = float(obj(m0).item()); opt = torch.optim.Adam(fr, lr=3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
    for ep in range(3000):
        opt.zero_grad(); lo = obj(m0); lo.backward(); torch.nn.utils.clip_grad_norm_(fr, 1.0); opt.step(); sch.step()
    print(f"polish: J {J_before:.4f} -> {float(obj(m0).item()):.4f}", flush=True); torch.save(m0.state_dict(), pol_p)
if getattr(m0, "sym_share", False): SKIP.add("f_logit")          # unused in the symmetric-share model
plist = [(k, p) for k, p in m0.named_parameters() if p.requires_grad and k not in SKIP]
lab = [(k, j) for k, p in plist for j in range(p.numel())]
with torch.no_grad():
    out = m0(b); msk = b["mask"] > 0
    r = torch.cat([((out["id"] - b["id_n"]) * torch.sqrt(b["w_id"])[:, None])[msk], ((out["ig"] - b["ig_n"]) * torch.sqrt(b["w_ig"])[:, None])[msk]])
SSR = float((r ** 2).sum()); N = r.numel(); p = len(lab); s2 = SSR / (N - p); THR = 3.84 * s2
J0 = float(obj(m0).item())
# Gauss-Newton on the same objective (transient residuals only, as before) for grid sizes
def resid(mm):
    out = mm(b); return torch.cat([((out["id"] - b["id_n"]) * torch.sqrt(b["w_id"])[:, None])[msk], ((out["ig"] - b["ig_n"]) * torch.sqrt(b["w_ig"])[:, None])[msk]])
params = [p_ for _, p_ in plist]
r0 = resid(m0); Jm = []
for i in range(r0.numel()):
    g = torch.autograd.grad(r0[i], params, retain_graph=True, allow_unused=True)
    Jm.append(torch.cat([(x if x is not None else torch.zeros_like(q)).reshape(-1) for x, q in zip(g, params)]))
Jm = torch.stack(Jm).detach().numpy().astype(float); F = Jm.T @ Jm
ev, V = np.linalg.eigh(F)
Finv = (V / np.maximum(ev, ev.max() * 1e-16)) @ V.T          # full inverse (no truncation of weak directions)
se_gn = np.sqrt(np.maximum(np.diag(Finv) * s2, 0)); flat = np.concatenate([q.detach().numpy().reshape(-1) for q in params])
print(f"{tag}: p={p} N={N} SSR={SSR:.3f} s2={s2:.4g} threshold dJ={THR:.4g} J0={J0:.4f}", flush=True)
def refit(m, k, j, val, epochs=150):
    P = dict(m.named_parameters()); tgt = P[k]
    mask = torch.ones_like(tgt); mask.view(-1)[j] = 0
    val = float(val)
    with torch.no_grad(): tgt.view(-1)[j] = val
    free = [q for kk, q in m.named_parameters() if q.requires_grad and kk not in SKIP]
    opt = torch.optim.Adam(free, lr=3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad(); lo = obj(m); lo.backward()
        tgt.grad.mul_(mask); torch.nn.utils.clip_grad_norm_(free, 1.0); opt.step(); sch.step()
        with torch.no_grad(): tgt.view(-1)[j] = val
    return float(obj(m).item())
res = {}
RP = os.path.join(OUT, f"{tag}_profiles.json")
if os.path.exists(RP): res = json.load(open(RP))
for idx, (k, j) in enumerate(lab):
    nm = f"{k}[{j}]"
    if nm in res: continue
    th = flat[idx]; step = max(se_gn[idx], 1e-3 * max(abs(th), 1.0))
    prof = {0.0: 0.0}; t0 = time.time()
    for side in (+1, -1):
        m = copy.deepcopy(m0); mult = 0.5; last = 0.0; crossed = False
        while mult <= 3 ** 5 * 3 + 1e-9:
            off = side * mult * step; d = refit(m, k, j, th + off) - J0; prof[off] = d
            if d > THR:
                crossed = True
                if mult == 0.5:          # crossed already at the first grid point: refine towards the optimum
                    mh = 0.25
                    for _ in range(6):
                        mt = copy.deepcopy(m0); dh = refit(mt, k, j, th + side * mh * step) - J0; prof[side * mh * step] = dh
                        if dh <= THR: break
                        mh /= 2
                break
            mult = mult + 0.5 if mult < 3 else mult * 2
        prof[f"crossed{'+' if side > 0 else '-'}"] = crossed
    offs = sorted(o for o in prof if isinstance(o, float)); vals = [prof[o] for o in offs]
    def bound(side):
        oo = [o for o in offs if o * side >= 0]; oo = sorted(oo, key=abs); vv = [prof[o] for o in oo]
        for a_, b_, va, vb in zip(oo[:-1], oo[1:], vv[:-1], vv[1:]):
            if va <= THR < vb: return a_ + (b_ - a_) * (THR - va) / (vb - va)
        return None
    lo, hi = bound(-1), bound(+1)
    res[nm] = dict(value=float(th), se_gn=float(se_gn[idx]), lo=None if lo is None else float(th + lo), hi=None if hi is None else float(th + hi),
                   min_dJ=float(min(vals)), profile=[[float(o), float(prof[o])] for o in offs], sec=time.time() - t0)
    json.dump(res, open(RP, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), nm, f"val {th:.4g} gnSE {se_gn[idx]:.3g} CI [{res[nm]['lo']}, {res[nm]['hi']}] minDJ {min(vals):.3g}", flush=True)
json.dump(dict(model=name, p=p, N=N, SSR=SSR, s2=s2, threshold=THR, J0=J0, eig=ev.tolist()), open(os.path.join(OUT, f"{tag}_meta.json"), "w"), indent=1)
print("finished")
