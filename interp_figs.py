"""Interpretation figures from the main model trained on all six D1 trajectories (3 seeds)."""
import os, pickle, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L
SUB = os.environ.get("INTERP_SUB", "interp"); MNAME = os.environ.get("INTERP_MODEL", L.MAIN); SUF = "" if SUB == "interp" else "_" + SUB
OD = os.path.join(L.OUT_DIR, SUB); FIG = os.path.join(L.OUT_DIR, "figs"); os.makedirs(FIG, exist_ok=True)
sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE)
models = []
for seed in L.SEEDS:
    p = os.path.join(OD, "models", f"main_all_s{seed}.pt")
    if os.path.exists(p):
        m = L.MODELS[MNAME](); m.load_state_dict(torch.load(p)); m.to(L.DEVICE).eval(); models.append((seed, m))
lines = []
vds = sorted({round(float(L.SEQ[t]["vd"][0]), 2) for t in L.D1_IDS})
with torch.no_grad():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    vg = torch.linspace(0.0, 0.6, 61)
    cols = plt.cm.coolwarm(np.linspace(0, 1, len(vds)))
    for seed, m in models:
        for c, vd in zip(cols, vds):
            vgn = (vg - sc.vg_c) / sc.vg_r; vdn = torch.full_like(vg, vd / sc.vd_r)
            seq = m.s_eq(vgn, vdn); k = m.rate(vgn, vdn, seq); C = m.log_C.exp()
            ax[0].plot(vg, (seq * C).sum(-1) * sc.ig_s * 1e6, color=c, lw=1, alpha=.8, label=f"V_d={vd:+.2f}" if seed == models[0][0] else None)
            for j, ls in zip(range(k.shape[-1]), ["-", "--", ":", "-."]):
                ax[1].semilogy(vg, 1e3 / k[:, j], ls, color=c, lw=1, alpha=.7)
        lines.append(f"seed {seed}: branch k_ref (1/s) = {np.round(m.log_kref.exp().numpy(), 3).tolist()}, "
                     f"C = {np.round(m.log_C.exp().numpy(), 3).tolist()}, f(V_d=0) = {torch.sigmoid(m.f_logit).item():.3f}, "
                     f"f slope = {m.f_vd.item():.3f}, leakage = {np.round((m.leak * sc.ig_s * 1e6).numpy(), 2).tolist()} µA (offset, slope per normalised V_g)")
    ax[0].set_xlabel("V_g (V)"); ax[0].set_ylabel("equilibrium charge Σ C_i s_eq,i (µC, offset arbitrary)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("V_g (V)"); ax[1].set_ylabel("branch time constant τ_i at equilibrium (ms)"); ax[1].set_title("branches: solid, dashed, dotted, dash-dot (fast to slow)")
    # charge check, every trajectory, seed 0 model
    seed, m = models[0]
    for c, tid in zip(cols, sorted(L.D1_IDS, key=lambda x: float(x.split("Vd")[1]))):
        s = L.SEQ[tid]; b = L.make_batch([s], sc); out = m(b, return_state=True); C = m.log_C.exp()
        leak = (m.leak[0] + m.leak[1] * b["vgn"][0]).numpy() * sc.ig_s
        q_meas = np.cumsum((s["ig"] - leak) * s["dt"]); s0 = m.s_eq(b["vg_init_n"], b["vdn"][:, 0])[0]
        q_mod = ((out["s"][0] - s0) * C).sum(-1).numpy() * sc.ig_s; tm = s["t0"] + s["dt"]
        ax[2].plot(tm, q_meas * 1e6, ".", color=c, ms=2); ax[2].plot(tm, q_mod * 1e6, "-", color=c, lw=1, label=tid)
        lines.append(f"{tid}: charge at 10 s, model {q_mod[-1]*1e6:.1f} µC vs ∫(I_g,meas − I_leak) {q_meas[-1]*1e6:.1f} µC")
    ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("charge (µC)"); ax[2].set_title("dots: ∫(I_g,meas − I_leak)dt; lines: model C·Δs (seed %d)" % seed, fontsize=9)
    ax[2].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"d1_interpretation{SUF}.png"), dpi=120); plt.close(fig)

    # KAN edge functions of the rate network and the equilibrium network (first layers), all seeds
    fig, ax = plt.subplots(2, 3, figsize=(15, 7)); xs = torch.linspace(-1, 1, 200)
    for r, (net, nin, title) in enumerate([("f_k", 3, "rate KAN"), ("f_eq", 2, "equilibrium KAN")]):
        for i, nm in enumerate(["V_g", "V_d", "mean s"][:nin]):
            for seed, m in models:
                lay = getattr(m, net).layers[0]
                for o in range(lay.d_out): ax[r, i].plot(xs, lay.edge_curve(i, o, xs), lw=.8, color=f"C{seed}")
            ax[r, i].set_title(f"{title}: input {nm} → hidden units (colour = seed)", fontsize=9); ax[r, i].set_xlabel("tanh-normalised input")
        if nin == 2: ax[r, 2].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"d1_kan_edges{SUF}.png"), dpi=110); plt.close(fig)
open(os.path.join(L.OUT_DIR, f"interp_summary{SUF}.txt"), "w").write("\n".join(lines)); print("\n".join(lines))
