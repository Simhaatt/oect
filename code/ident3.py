"""Item 4 (second version): profile likelihood with L-BFGS refits in double precision.
python ident3.py "<reduced model>" <tag> "<full model>" [param indices to profile, e.g. 0-10]
- Reference: full model fitted as in the paper (600 epochs Adam, transfer weight 1), mapped exactly onto the reduced parameters,
  then minimised with L-BFGS (strong Wolfe) to convergence.  If any profile point lies more than half a threshold below the
  reference, the reference is replaced by that point and profiling restarts (at most 3 times).
- Objective J = NB*(L_transients + L_T) (NB = number of scored bins), so the transient part is the sum of squared normalised residuals.
- 95% threshold dJ = 3.84*s2, s2 = SSR/(N - p) at the reference.  Grid: +-0.5..3 GN SE in steps of 0.5 SE, then doubling to 768 SE."""
import os, sys, json, time, copy, numpy as np, torch
import oect_lib as L
torch.set_default_dtype(torch.float64)
name, tag, full = sys.argv[1], sys.argv[2], sys.argv[3]
sel = sys.argv[4] if len(sys.argv) > 4 else None
NORM = os.environ.get("NORM", "0") == "1"     # exact reparameterisation: q_i = a_i (charge), h_i = g1_i * a_i (conductance per normalised state)
import torch.nn as nn
class Norm(nn.Module):
    def __init__(s, base):
        super().__init__(); s.base = base; s.sym_share = getattr(base, "sym_share", False)
        s.q = nn.Parameter(base.cm_a.detach().clone()); s.h = nn.Parameter((base.g1 * base.cm_a).detach().clone())
        base.cm_a.requires_grad_(False); base.g1.requires_grad_(False)
    def forward(s, b):
        a = torch.where(s.q.abs() < 1e-12, torch.full_like(s.q, 1e-12), s.q)
        return torch.func.functional_call(s.base, {"cm_a": a, "g1": s.h / a}, (b,))
OUT = os.path.join(L.OUT_DIR, "ident3"); os.makedirs(OUT, exist_ok=True)
sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE)
dbl = lambda d: {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in d.items()}
b = dbl(L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc))
tb = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1); tb = dict(tb, batch=dbl(tb["batch"]), target=tb["target"].double())
NB = int(b["mask"].sum().item()); SKIP = {"log_kref", "res_scale"}
def obj(m):
    l = L.loss_fn(m(b), b)[0] + L.transfer_loss(m, tb); return l * NB
def free_params(m): return [q for k, q in m.named_parameters() if q.requires_grad and k.split(".")[-1] not in SKIP]
def lbfgs(m, params, iters=300, fix=None):
    opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = obj(m); l.backward()
        if fix is not None:
            t, j = fix; t.grad.view(-1)[j] = 0.0
        return l
    try: opt.step(closure)
    except Exception as e: print("lbfgs error", e, flush=True)
    return float(obj(m).item())
ref_p = os.path.join(OUT, f"{tag}_ref.pt")
m0 = L.MODELS[name]().double()
if getattr(m0, "sym_share", False): SKIP.add("f_logit")
if os.path.exists(ref_p) and NORM: m0 = Norm(m0); m0.load_state_dict(torch.load(ref_p))
elif os.path.exists(ref_p): m0.load_state_dict(torch.load(ref_p))
else:
    L.set_seed(0); mf = L.MODELS[full]()
    b32 = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc); tb32 = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1)
    L.train(mf, b32, 600, lr=1e-2, tb=tb32, tr_w=1.0)
    sd = {k: v.clone().double() for k, v in mf.state_dict().items()}; C = sd["log_C"].exp()
    sd["cm_a"] = sd["cm_a"] * C; sd["g0"] = sd["g0"] + (sd["g1"] * sd["cm_b"]).sum(); sd["g1"] = sd["g1"] / C
    sd["cm_b"] = torch.zeros_like(sd["cm_b"]); sd["log_C"] = torch.zeros_like(sd["log_C"]); m0.load_state_dict(sd)
    J_adam = float(obj(m0).item())
    for _ in range(5): J = lbfgs(m0, free_params(m0))
    print(f"reference: Adam fit J = {J_adam:.4f} -> L-BFGS J = {J:.4f}", flush=True)
    if NORM: m0 = Norm(m0); print(f"normalised: J = {float(obj(m0).item()):.4f}", flush=True)
    torch.save(m0.state_dict(), ref_p)
def gn_se(m):
    params = free_params(m); out = m(b); msk = b["mask"] > 0
    r = torch.cat([((out["id"] - b["id_n"]) * torch.sqrt(b["w_id"])[:, None])[msk], ((out["ig"] - b["ig_n"]) * torch.sqrt(b["w_ig"])[:, None])[msk]])
    J = []
    for i in range(r.numel()):
        g = torch.autograd.grad(r[i], params, retain_graph=True, allow_unused=True)
        J.append(torch.cat([(x if x is not None else torch.zeros_like(q)).reshape(-1) for x, q in zip(g, params)]))
    J = torch.stack(J).detach().numpy(); F = J.T @ J; ev, V = np.linalg.eigh(F); Fi = (V / np.maximum(ev, ev.max() * 1e-16)) @ V.T
    SSR = float((r ** 2).sum()); N = r.numel(); p = J.shape[1]; s2 = SSR / (N - p)
    return np.sqrt(np.maximum(np.diag(Fi) * s2, 0)), s2, SSR, N, p, ev
labels = [(k, j) for k, q in m0.named_parameters() if q.requires_grad and k.split(".")[-1] not in SKIP for j in range(q.numel())]
idx_all = list(range(len(labels)))
if sel: a_, b_ = map(int, sel.split("-")); idx_all = [i for i in idx_all if a_ <= i <= b_]
RP = os.path.join(OUT, f"{tag}_profiles{'_' + sel if sel else ''}.json")
for restart in range(4):
    se, s2, SSR, N, p, ev = gn_se(m0); THR = 3.84 * s2; J0 = float(obj(m0).item())
    flat = np.concatenate([q.detach().numpy().reshape(-1) for q in free_params(m0)])
    json.dump(dict(model=name, p=p, N=N, SSR=SSR, s2=s2, threshold=THR, J0=J0, eig=ev.tolist(), restart=restart), open(os.path.join(OUT, f"{tag}_meta{'_' + sel if sel else ''}.json"), "w"), indent=1)
    print(f"[restart {restart}] p={p} N={N} SSR={SSR:.4f} s2={s2:.5f} thr={THR:.4f} J0={J0:.4f}", flush=True)
    res = {}; better = None
    for idx in idx_all:
        k, j = labels[idx]; nm = f"{k}[{j}]"; th = float(flat[idx]); step = max(se[idx], 1e-4 * max(abs(th), 1.0)); prof = {0.0: 0.0}; t0 = time.time()
        for side in (+1, -1):
            m = copy.deepcopy(m0); mult = 0.5
            while mult <= 768 + 1e-9:
                off = side * mult * step; P = dict(m.named_parameters())
                with torch.no_grad(): P[k].view(-1)[j] = th + off
                d = lbfgs(m, free_params(m), iters=200, fix=(P[k], j)) - J0; prof[off] = d
                if d < -0.5 * THR: better = copy.deepcopy(m); break
                if d > THR:
                    if mult == 0.5:                     # crossed at the first point: halve towards the optimum
                        mh = 0.25
                        for _ in range(6):
                            mt = copy.deepcopy(m0); Pt = dict(mt.named_parameters())
                            with torch.no_grad(): Pt[k].view(-1)[j] = th + side * mh * step
                            dh = lbfgs(mt, free_params(mt), iters=200, fix=(Pt[k], j)) - J0; prof[side * mh * step] = dh
                            if dh <= THR: break
                            mh /= 2
                    break
                mult = mult + 0.5 if mult < 3 else mult * 2
            if better is not None: break
        if better is not None:
            print(f"  lower optimum found while profiling {nm} (dJ = {d:.4f}); restarting", flush=True); break
        offs = sorted(prof);
        def bound(side):
            oo = sorted([o for o in offs if o * side >= 0], key=abs); vv = [prof[o] for o in oo]
            for a1, b1, va, vb in zip(oo[:-1], oo[1:], vv[:-1], vv[1:]):
                if va <= THR < vb: return a1 + (b1 - a1) * (THR - va) / (vb - va)
            return None
        lo, hi = bound(-1), bound(+1)
        res[nm] = dict(value=th, se_gn=float(se[idx]), lo=None if lo is None else th + lo, hi=None if hi is None else th + hi,
                       min_dJ=float(min(prof.values())), profile=[[float(o), float(prof[o])] for o in offs], sec=time.time() - t0)
        json.dump(res, open(RP, "w"), indent=1)
        print(time.strftime("%H:%M:%S"), nm, f"val {th:.4g} gnSE {se[idx]:.3g} CI [{res[nm]['lo']}, {res[nm]['hi']}] minDJ {res[nm]['min_dJ']:.3g} ({time.time()-t0:.0f}s)", flush=True)
    if better is None: break
    for _ in range(3): lbfgs(better, free_params(better))
    m0 = better; torch.save(m0.state_dict(), ref_p)
print("finished")
