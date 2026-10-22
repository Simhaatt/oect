"""Fig 7: what the models learned. Fig 8: ngspice compact model."""
import os, glob, pickle, json, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L
OUT = L.OUT_DIR; FIG = os.path.join(OUT, "paper_figs"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE)
def models(sub, name):
    out = []
    for s in L.SEEDS:
        p = os.path.join(OUT, sub, "models", f"main_all_s{s}.pt")
        if os.path.exists(p):
            m = L.MODELS[name](); m.load_state_dict(torch.load(p), strict=False); m.eval(); out.append(m)
    return out
M4 = models("interp4", "HybridODE-KAN 4-branch (var.)"); MV = models("interpv3", "HybridODE-KAN 4b Veff (v3)")
vds = [-0.4, -0.05, -0.01, 0.01, 0.05, 0.4]; cols = plt.cm.coolwarm(np.linspace(0, 1, 6))
fig, ax = plt.subplots(2, 2, figsize=(6.2, 4.8))
summary = {}
with torch.no_grad():
    vg = torch.linspace(0.0, 0.6, 61); vgn = (vg - sc.vg_c) / sc.vg_r
    # a: branch time constants, free-Vd 4-branch model, Vd = +-0.05 V
    for mi, m in enumerate(M4):
        for c, vd in zip(cols, vds):
            if abs(vd) != 0.05: continue
            vdn = torch.full_like(vg, vd / sc.vd_r); se = m.s_eq(vgn, vdn); k = m.rate(vgn, vdn, se)
            for j, ls in enumerate(["-", "--", ":", "-."]): ax[0, 0].semilogy(vg, 1 / k[:, j], ls, color=c, lw=.9, alpha=.8)
    ax[0, 0].set_xlabel("$V_G$ (V)"); ax[0, 0].set_ylabel("branch time constant $1/k_i$ (s)")
    ax[0, 0].set_title("a  four branches span 5 ms to 5 s\n(free-$V_D$ model, 3 seeds, $V_D=\\pm$0.05 V)", loc="left")
    # b, c: equilibrium charge of the FREE model vs V_G and vs V_G - alpha V_D (no Veff prior in this model)
    Q = {}
    for c, vd in zip(cols, vds):
        qs = []
        for m in M4:
            vdn = torch.full_like(vg, vd / sc.vd_r); qs.append((m.s_eq(vgn, vdn) * m.log_C.exp()).sum(-1).numpy() * sc.ig_s * 1e6)
        q = np.mean(qs, 0); q = q - q[0] if vd == vds[0] else q; Q[vd] = np.mean(qs, 0)
        ax[0, 1].plot(vg, Q[vd] - Q[vd][0], color=c, lw=1.1, label=f"{vd:+.2f} V")
    ax[0, 1].set_xlabel("$V_G$ (V)"); ax[0, 1].set_ylabel("equilibrium charge (µC, rel. to $V_G$=0)"); ax[0, 1].legend(title="$V_D$", frameon=False, ncol=2)
    ax[0, 1].set_title("b  learned equilibrium charge\n(free-$V_D$ model)", loc="left")
    # find alpha that best collapses the free model's curves for |Vd| = 0.4 V onto the small-Vd curve
    ref = np.mean([Q[v] for v in (-0.01, 0.01)], 0); vgnp = vg.numpy()
    def err(a):
        e = 0
        for vd in (-0.4, 0.4):
            x = vgnp - a * vd; ok = (x >= vgnp[0]) & (x <= vgnp[-1])
            e += np.mean((np.interp(x[ok], vgnp, ref) - Q[vd][ok]) ** 2)
        return e
    alphas = np.linspace(0, 1.5, 151); best = alphas[np.argmin([err(a) for a in alphas])]; summary["collapse_alpha_free_model"] = float(best)
    # d: charge closure, free-Vd 4-branch model
    m = M4[0]
    for c, tid in zip(cols, sorted(L.D1_IDS, key=lambda x: float(x.split("Vd")[1]))):
        s = L.SEQ[tid]; b = L.make_batch([s], sc); o = m(b, return_state=True); C = m.log_C.exp()
        leak = m.leak_current(b["vgn"][0], b["vdn"][0]).numpy() * sc.ig_s
        qm = np.cumsum((s["ig"] - leak) * s["dt"]); s0 = m.s_eq(b["vg_init_n"], b["vdn"][:, 0])[0]
        qp = ((o["s"][0] - s0) * C).sum(-1).numpy() * sc.ig_s; tm = s["t0"] + s["dt"]
        ax[1, 0].plot(tm, qm * 1e6, ".", color=c, ms=1.6); ax[1, 0].plot(tm, qp * 1e6, "-", color=c, lw=1)
    ax[1, 0].set_xlabel("t (s)"); ax[1, 0].set_ylabel("channel charge (µC)")
    ax[1, 0].set_title("c  charge check (dots: ∫($I_G$−$I_{leak}$)d$t$,\nlines: model $\\Sigma C_i\\Delta s_i$)", loc="left")
    # e: learned alpha in the Veff models across folds and seeds
    al = {"KAN $V_\\mathrm{eff}$": [], "KAN $V_\\mathrm{eff}$+$V_D$": [], "C1 closed form": []}
    for p in glob.glob(os.path.join(OUT, "d1x*", "models", "*.pt")):
        n = os.path.basename(p)
        key = "KAN $V_\\mathrm{eff}$" if "4b_Veff_(v3)" in n else ("KAN $V_\\mathrm{eff}$+$V_D$" if "Veff+Vd_(v3)" in n else ("C1 closed form" if "C1" in n else None))
        if key: al[key].append(float(torch.load(p)["alpha"]))
    for i, (k_, v) in enumerate(al.items()):
        ax[1, 1].plot(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v, "o", ms=3, alpha=.8); summary["alpha_" + k_] = (float(np.mean(v)), float(np.std(v)), len(v))
    ax[1, 1].axhline(0.5, color="k", ls=":", lw=.8); ax[1, 1].text(2.3, 0.51, "Bernards: 1/2", fontsize=6, ha="right")
    ax[1, 1].set_xticks(range(3)); ax[1, 1].set_xticklabels(["KAN\n$V_\\mathrm{eff}$", "KAN\n$V_\\mathrm{eff}$+$V_D$", "closed\nform C1"], fontsize=6.5); ax[1, 1].set_ylabel("learned α")
    ax[1, 1].set_title("d  learned α per fold and seed", loc="left"); ax[1, 1].set_ylim(0, 1)
    # f: KAN locality: share of spline coefficients that receive gradient
    b_all = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc)
    rows = []
    for name in ["HybridODE-KAN 4-branch (var.)", "HybridODE-KAN 4b Veff (v3)"]:
        with torch.enable_grad():
            mm = L.MODELS[name](); o = mm(b_all); Lx, _, _ = L.loss_fn(o, b_all); Lx.backward()
        tot = act = 0
        for mod in mm.modules():
            if isinstance(mod, L.KANLayer):
                g = mod.spline_w.grad; tot += g.numel(); act += int((g.abs() > 0).sum())
        rows.append((name, act, tot))
    summary["kan_active_coeffs"] = rows
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_interpretation.png")); fig.savefig(os.path.join(FIG, "fig7_interpretation.pdf")); plt.close(fig)
json.dump(summary, open(os.path.join(OUT, "fig7_summary.json"), "w"), indent=1, default=str); print(summary)

# ---------------------------------------------------------------- Fig 8: ngspice
import pandas as pd
SP = os.path.join(OUT, "spice")
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
for j, tid in enumerate(["D1_Vd-0.40", "D1_Vd+0.05"]):
    d = np.loadtxt(os.path.join(SP, tid + ".dat")); t = d[:, 0]; ig = -d[:, 1]; idd = -d[:, 3]; s = L.SEQ[tid]; tm = s["t0"] + s["dt"] / 2
    ax[j].plot(tm, s["id"] * 1e3, ".", color="k", ms=1.8, label="measured $I_D$"); ax[j].plot(t, idd * 1e3, color="#e08e0b", lw=1, label="ngspice C1 $I_D$")
    a2 = ax[j].twinx(); a2.plot(tm, s["ig"] * 1e3, ".", color="#999999", ms=1.5); a2.plot(t, ig * 1e3, color="#1f4e9c", lw=.9); a2.set_ylabel("$I_G$ (mA)", color="#1f4e9c")
    a2.spines["right"].set_visible(True); ax[j].set_xscale("symlog", linthresh=1e-2); a2.set_xscale("symlog", linthresh=1e-2)
    ax[j].set_xlabel("t (s)"); ax[j].set_ylabel("$I_D$ (mA)"); ax[j].set_title(f"{'ab'[j]}  ngspice vs measurement, $V_D$ = {float(tid.split('Vd')[1]):+.2f} V", loc="left", fontsize=7)
ax[0].legend(frameon=False, fontsize=6, loc="upper left")
o = np.loadtxt(os.path.join(SP, "inverter.dat"))
ax[2].plot(o[:, 0], o[:, 3], color="#999999", lw=.8, label="$V_G$"); ax[2].plot(o[:, 0], o[:, 1], color="#d1495b", lw=1, label="$V_\\mathrm{out}$")
ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("V"); ax[2].legend(frameon=False, fontsize=6); ax[2].set_title("c  inverter: 100 Ω load, $V_{DD}$ = −0.4 V", loc="left", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_spice.png")); fig.savefig(os.path.join(FIG, "fig8_spice.pdf")); plt.close(fig)
