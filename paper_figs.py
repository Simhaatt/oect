"""Publication figures from saved predictions.  python paper_figs.py OUT_DIR"""
import os, sys, glob, pickle, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/oect/run/out"
FIG = os.path.join(OUT, "paper_figs"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
def load(stage):
    p = os.path.join(OUT, stage, "preds.pkl"); return pickle.load(open(p, "rb")) if os.path.exists(p) else {}
d1 = load("d1")
for d in sorted(glob.glob(os.path.join(OUT, "d1x*"))): d1.update(load(os.path.basename(d)))

NAMES = {"HybridODE-KAN 4-branch (var.)": "Hybrid KAN (free $V_D$)", "HybridODE-KAN 4b Veff (v3)": "Hybrid KAN ($V_\\mathrm{eff}$)",
         "HybridODE-KAN 4b Veff+Vd (v3)": "Hybrid KAN ($V_\\mathrm{eff}$+$V_D$)", "Compact closed-form 4b Veff (C1)": "Closed-form compact (C1)",
         "Diffusion-type (B7)": "Diffusion model", "Bernards-type (B1)": "Bernards-type", "GRU (B4)": "GRU", "Latent ODE (B6)": "Latent ODE",
         "HybridODE-MLP (abl.)": "Hybrid MLP (free $V_D$, 3 br.)", "HybridODE-KAN 1-branch (abl.)": "Hybrid KAN, 1 branch",
         "Bounded KAN-GRU (B5)": "Bounded KAN-GRU", "Static MLP (B3)": "Static MLP", "Bisquert-type (B2)": "Bisquert-type (1 τ)",
         "HybridODE-KAN (main)": "Hybrid KAN, 3 branches"}
COL = {"HybridODE-KAN 4-branch (var.)": "#1f4e9c", "HybridODE-KAN 4b Veff (v3)": "#d1495b", "HybridODE-KAN 4b Veff+Vd (v3)": "#8e44ad",
       "Compact closed-form 4b Veff (C1)": "#e08e0b", "Diffusion-type (B7)": "#2a9d8f", "Bernards-type (B1)": "#7f7f7f", "GRU (B4)": "#4d4d4d",
       "Latent ODE (B6)": "#9c755f", "HybridODE-MLP (abl.)": "#76b7b2", "Bounded KAN-GRU (B5)": "#b07aa1", "Static MLP (B3)": "#bab0ac",
       "HybridODE-KAN 1-branch (abl.)": "#a6c8ff", "Bisquert-type (B2)": "#c9c9c9", "HybridODE-KAN (main)": "#5b8bd6"}

def segs(vg):
    ch = np.flatnonzero(np.abs(np.diff(vg)) > 1e-9) + 1; e = np.r_[0, ch, len(vg)]; return list(zip(e[:-1], e[1:]))

# ------------------------------------------------------------------ Fig 2: data overview
import oect_lib as L
fig = plt.figure(figsize=(7.1, 4.2)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25])
cm = plt.cm.coolwarm(np.linspace(0, 1, 6))
a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]); a3, a4 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
for c, tid in zip(cm, sorted(L.D1_IDS, key=lambda x: float(x.split("Vd")[1]))):
    d = L.get_traj(tid); a1.plot(d.t, d.id * 1e3, color=c, lw=.8, label=f"{float(tid.split('Vd')[1]):+.2f} V"); a2.plot(d.t, d.ig * 1e3, color=c, lw=.8)
    s = L.SEQ[tid]
    for a, b_ in segs(s["vg"]):
        tau = np.cumsum(s["dt"][a:b_]); a4.loglog(tau, np.abs(s["ig"][a:b_] - s["ig"][b_ - 5:b_].mean()) * 1e3, color=c, lw=.8, ls="-" if a == 0 else "--")
a1.set_ylabel("$I_D$ (mA)"); a2.set_ylabel("$I_G$ (mA)"); a2.set_xlabel("t (s)"); a1.legend(title="$V_D$", ncol=2, frameon=False)
a1.set_title("a  D1: PEDOT:PSS, gate steps 0→0.3→0.5 V", loc="left")
a3.axis("off")
a3.text(0, .95, "D1 (Zhang & Bisquert)\n6 records, 0.5 ms, 10 s\nsteps at t = 0 and 5 s\n\nD2 (Kim, Kimpel, Giovannitti, Müller)\np(g3TT-T2), accumulation mode\n1 record, 1 ms, 400 s\ntriangular sweep + 10 mV, 10 Hz sine\n$V_D$ = 10.2 mV", va="top", fontsize=7)
a4.set_xlabel("time since step (s)"); a4.set_ylabel("$|I_G - I_G^\\infty|$ (mA)"); a4.set_title("b  gate-current decay (solid: 1st step, dashed: 2nd)", loc="left")
dd = L.get_traj("D2_sweep"); a5 = fig.add_subplot(gs[0, 2]); a6 = fig.add_subplot(gs[1, 2], sharex=a5)
a5.plot(dd.t, dd.vg, lw=.3, color="k"); a5b = a5.twinx(); a5b.plot(dd.t, dd.id * 1e6, lw=.3, color="#d1495b"); a5b.set_ylabel("$I_D$ (µA)", color="#d1495b")
a5.set_ylabel("$V_G$ (V)"); a5.set_title("c  D2: sweep + 10 Hz sine", loc="left"); a5b.spines["right"].set_visible(True)
a6.plot(dd.t, dd.ig * 1e9, lw=.2, color="#1f4e9c"); a6.set_ylabel("$I_G$ (nA)"); a6.set_xlabel("t (s)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_data.png")); fig.savefig(os.path.join(FIG, "fig2_data.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: held-out predictions + error vs time since step
show = ["HybridODE-KAN 4-branch (var.)", "Diffusion-type (B7)", "GRU (B4)"]
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4))
for j, tr in enumerate(["D1_Vd-0.05", "D1_Vd+0.01"]):
    for nm in show:
        ks = [k for k in d1 if k[1] == nm and k[5] == tr and k[4] == "normal" and k[3] == 0]
        if not ks: continue
        r = d1[ks[0]]; tm = r["t0"] + r["dt"] / 2
        if nm == show[0]:
            ax[0, j].plot(tm, r["id"] * 1e3, ".", color="k", ms=2, label="measured"); ax[1, j].plot(tm, r["ig"] * 1e3, ".", color="k", ms=2)
        ax[0, j].plot(tm, r["pid"] * 1e3, color=COL[nm], lw=1, label=NAMES[nm]); ax[1, j].plot(tm, r["pig"] * 1e3, color=COL[nm], lw=1)
    for a_ in ax[:, j]: a_.set_xscale("symlog", linthresh=1e-2); a_.set_xlim(0, 10)
    ax[0, j].set_title(f"{'ab'[j]}  held out: $V_D$ = {float(tr.split('Vd')[1]):+.2f} V", loc="left"); ax[1, j].set_xlabel("t (s)")
ax[0, 0].set_ylabel("$I_D$ (mA)"); ax[1, 0].set_ylabel("$I_G$ (mA)")
h1, l1 = ax[0, 0].get_legend_handles_labels()
ERRM = ["HybridODE-KAN 4-branch (var.)", "HybridODE-KAN 4b Veff (v3)", "Compact closed-form 4b Veff (C1)", "Diffusion-type (B7)", "GRU (B4)", "Latent ODE (B6)"]
for i, q in enumerate(["id", "ig"]):
    a_ = ax[i, 2]
    for nm in ERRM:
        E, T = [], []
        for k, r in d1.items():
            if k[1] != nm or k[4] != "normal" or abs(float(k[5].split("Vd")[1])) > 0.1: continue
            for a0, b0 in segs(r["vg"]):
                T.append(np.cumsum(r["dt"][a0:b0])); E.append(np.abs(r["p" + q][a0:b0] - r[q][a0:b0]) / np.abs(r[q]).max())
        if not T: continue
        T, E = np.concatenate(T), np.concatenate(E); ed = np.geomspace(4e-4, 5.5, 16); c = np.sqrt(ed[1:] * ed[:-1])
        med = [np.median(E[(T >= lo) & (T < hi)]) if ((T >= lo) & (T < hi)).any() else np.nan for lo, hi in zip(ed[:-1], ed[1:])]
        a_.loglog(c, med, color=COL[nm], lw=1.1, label=NAMES[nm])
    a_.set_xlabel("time since gate step (s)"); a_.set_ylabel(f"median |error| / max|{'$I_D$' if q == 'id' else '$I_G$'}|")
    a_.set_title(f"{'cd'[i]}  error vs time, within range", loc="left")
h2, l2 = ax[0, 2].get_legend_handles_labels()
seen = set(); H, Lb = [], []
for h, l in zip(h1 + h2, l1 + l2):
    if l not in seen: seen.add(l); H.append(h); Lb.append(l)
fig.legend(H, Lb, loc="lower center", ncol=4, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(FIG, "fig3_d1_within.png")); fig.savefig(os.path.join(FIG, "fig3_d1_within.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig 4: metric panel (within range), charge per step, trade-off
t1 = pd.read_csv(os.path.join(OUT, "d1_metrics_per_traj.csv")); t1 = t1[t1.condition == "normal"]
t1["absvd"] = t1.traj.str.split("Vd").str[1].astype(float).abs()
order = ["HybridODE-KAN 4-branch (var.)", "HybridODE-KAN 4b Veff+Vd (v3)", "HybridODE-KAN 4b Veff (v3)", "Compact closed-form 4b Veff (C1)",
         "HybridODE-MLP (abl.)", "Diffusion-type (B7)", "GRU (B4)", "Latent ODE (B6)", "Bernards-type (B1)", "Bounded KAN-GRU (B5)"]
mets = [("R2_id", "R$^2$ of $I_D$"), ("R2_ig", "R$^2$ of $I_G$"), ("charge_err_pct", "transient charge error (%)"), ("ig_t90_err_dec", "$t_{90}$ error of $I_G$ (decades)")]
fig = plt.figure(figsize=(7.1, 5.6)); gs4 = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.45, wspace=0.12)
inner = t1[t1.absvd < .1]; outer = t1[t1.absvd > .1]
for i, (m, lab) in enumerate(mets):
    a_ = fig.add_subplot(gs4[0, i])
    for y, nm in enumerate(order):
        v = inner[inner.model == nm].groupby("traj")[m].mean().values
        if not len(v): continue
        a_.plot(v, np.full(len(v), y) + np.linspace(-.18, .18, len(v)), "o", ms=2.6, color=COL[nm], alpha=.85); a_.plot([np.mean(v)], [y], "|", ms=10, mew=1.4, color="k")
    a_.set_yticks(range(len(order))); a_.set_yticklabels([NAMES[n] for n in order] if i == 0 else []); a_.set_ylim(len(order) - .5, -.5); a_.set_xlabel(lab)
    if m == "R2_id": a_.set_xlim(0.45, 1.0)
    if m == "R2_ig": a_.set_xlim(0.75, 1.0)
    if m == "charge_err_pct": a_.set_xscale("log"); a_.set_xticks([5, 10, 30, 100]); a_.set_xticklabels(["5", "10", "30", "100"])
    if m == "ig_t90_err_dec": a_.set_xlim(0, 0.45)
    a_.grid(axis="x", lw=.3, alpha=.5)
    if i == 0: a_.set_title("a  within-range folds: dots = held-out records (seed mean), bar = mean", loc="left")
gsb = gs4[1, :].subgridspec(1, 2, wspace=0.42)
a_ = fig.add_subplot(gsb[0, 0])
for nm in ["HybridODE-KAN 4-branch (var.)", "Compact closed-form 4b Veff (C1)", "Diffusion-type (B7)", "Latent ODE (B6)", "GRU (B4)"]:
    qm, qp = [], []
    for k, r in d1.items():
        if k[1] != nm or k[4] != "normal" or abs(float(k[5].split("Vd")[1])) > 0.1: continue
        for a0, b0 in segs(r["vg"]):
            dt = r["dt"][a0:b0]; tau = np.cumsum(dt); sl = tau >= tau[-1] * .9
            f = lambda x: np.sum((x - np.average(x[sl], weights=dt[sl])) * dt)
            qm.append(f(r["ig"][a0:b0])); qp.append(f(r["pig"][a0:b0]))
    a_.plot(np.array(qm) * 1e6, np.array(qp) * 1e6, "o", ms=3, color=COL[nm], alpha=.75, label=NAMES[nm])
lim = [20, 300]; a_.plot(lim, lim, "k:", lw=.8); a_.set_xlim(80, 145); a_.set_ylim(20, 300)
a_.set_xlabel("measured transient charge per step (µC)"); a_.set_ylabel("predicted (µC)"); a_.legend(frameon=False, fontsize=6)
a_.set_title("b  transient charge per step (within range)", loc="left")
a_ = fig.add_subplot(gsb[0, 1])
for nm in order:
    x = inner[inner.model == nm].charge_err_pct.mean(); y = outer[outer.model == nm].NRMSE_pct_id.median()
    if np.isnan(x) or np.isnan(y): continue
    a_.plot(x, y, "o", ms=5, color=COL[nm]); a_.annotate(NAMES[nm].replace("Hybrid ", ""), (x, y), fontsize=5.5, xytext=(4, 1), textcoords="offset points")
a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("within-range transient charge error (%)"); a_.set_ylabel("NRMSE of $I_D$ at $|V_D|$ = 0.4 V (%)")
a_.set_xticks([10, 20, 50, 100]); a_.set_xticklabels(["10", "20", "50", "100"]); a_.set_yticks([10, 20, 50, 100, 200]); a_.set_yticklabels(["10", "20", "50", "100", "200"])
a_.set_title("c  in-range accuracy vs extrapolation", loc="left")
fig.subplots_adjust(left=0.2, right=0.97, top=0.93, bottom=0.08)

fig.savefig(os.path.join(FIG, "fig4_metrics.png")); fig.savefig(os.path.join(FIG, "fig4_metrics.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig 5: extrapolation traces at |Vd| = 0.4 V
fig, ax = plt.subplots(2, 2, figsize=(7.1, 3.8), sharex=True)
for j, tr in enumerate(["D1_Vd+0.40", "D1_Vd-0.40"]):
    for nm in ["HybridODE-KAN 4-branch (var.)", "HybridODE-KAN 4b Veff (v3)", "Compact closed-form 4b Veff (C1)", "Diffusion-type (B7)", "GRU (B4)"]:
        ks = [k for k in d1 if k[1] == nm and k[5] == tr and k[4] == "normal" and k[3] == 0]
        if not ks: continue
        r = d1[ks[0]]; tm = r["t0"] + r["dt"] / 2
        if nm.startswith("HybridODE-KAN 4-branch"):
            ax[0, j].plot(tm, r["id"] * 1e3, ".", color="k", ms=2, label="measured"); ax[1, j].plot(tm, r["ig"] * 1e3, ".", color="k", ms=2)
        ax[0, j].plot(tm, r["pid"] * 1e3, color=COL[nm], lw=1, label=NAMES[nm]); ax[1, j].plot(tm, r["pig"] * 1e3, color=COL[nm], lw=1)
    for a in ax[:, j]: a.set_xscale("symlog", linthresh=1e-2)
    ax[0, j].set_title(f"{'ab'[j]}  $V_D$ = {float(tr.split('Vd')[1]):+.2f} V (trained on $|V_D|$ ≤ 0.05 V)", loc="left"); ax[1, j].set_xlabel("t (s)")
    lo, hi = np.percentile(d1[[k for k in d1 if k[5] == tr][0]]["id"] * 1e3, [0, 100]); ax[0, j].set_ylim(lo - .6 * (hi - lo) - .5, hi + .6 * (hi - lo) + .5)
ax[0, 0].set_ylabel("$I_D$ (mA)"); ax[1, 0].set_ylabel("$I_G$ (mA)"); ax[0, 1].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_extrapolation.png")); fig.savefig(os.path.join(FIG, "fig5_extrapolation.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig 6: D2 transfer
sys.argv = [sys.argv[0], OUT]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.py")).read().split("# ------------------------------------------------------------------ run")[0]
G = {}; exec(src, G)
d2 = {}
for tag in ["d2v3", "d2v3ac", "d2b7", "d2"]:
    for k, v in load(tag).items(): d2[(tag,) + k[1:]] = v
sel = [("d2v3ac", "L2 full fine-tune", "Hybrid KAN ($V_\\mathrm{eff}$), D1-pretrained + fine-tuned + AC loss", "#d1495b"),
       ("d2v3", "L3 from scratch", "Hybrid KAN ($V_\\mathrm{eff}$), from scratch", "#e08e0b"),
       ("d2b7", "Diffusion-type (B7)", "Diffusion model, fitted on cycle 1", "#2a9d8f"),
       ("d2", "GRU (B4)", "GRU, trained on cycle 1", "#4d4d4d")]
fig = plt.figure(figsize=(7.1, 5.0)); g2 = fig.add_gridspec(3, 2)
A, B, Cc, D, E = fig.add_subplot(g2[0, :]), fig.add_subplot(g2[1, 0]), fig.add_subplot(g2[1, 1]), fig.add_subplot(g2[2, 0]), fig.add_subplot(g2[2, 1])
first = True
for tag, lab, txt, col in sel:
    ks = sorted(k for k in d2 if k[0] == tag and k[1] == lab and k[3] == 0)
    if not ks: continue
    T, M, P, AM, AP, GM, GP, IG, PG = [], [], [], [], [], [], [], [], []
    for k in ks:
        r = d2[k]; bn = r["burn"]; t = r["t0"]
        T.append(t[bn:]); M.append(G["lowpass"](r["id"], t)[bn:]); P.append(G["lowpass"](r["pid"], t)[bn:])
        AM.append(G["lockin"](r["id"] - r["id"].mean(), t)[0][bn:]); AP.append(G["lockin"](r["pid"] - r["pid"].mean(), t)[0][bn:])
        GM.append(G["lockin"](r["ig"] - r["ig"].mean(), t)[0][bn:]); GP.append(G["lockin"](r["pig"] - r["pig"].mean(), t)[0][bn:])
        IG.append(r["ig"][bn:]); PG.append(r["pig"][bn:])
    c = np.concatenate; T = c(T)
    if first:
        A.plot(T, c(M) * 1e6, color="k", lw=1.6, label="measured"); B.plot(T, c(AM) * 1e9, color="k", lw=1.6); Cc.plot(T, c(GM) * 1e9, color="k", lw=1.6)
        z1 = (T > 259) & (T < 259.4); z2 = (T > 331) & (T < 331.4); D.plot((T[z1] - 259) * 1e3, c(IG)[z1] * 1e9, color="k", lw=1.4); E.plot((T[z2] - 331) * 1e3, c(IG)[z2] * 1e9, color="k", lw=1.4); first = False
    A.plot(T, c(P) * 1e6, color=col, lw=.9, label=txt); B.plot(T, c(AP) * 1e9, color=col, lw=.9); Cc.plot(T, c(GP) * 1e9, color=col, lw=.9)
    D.plot((T[z1] - 259) * 1e3, c(PG)[z1] * 1e9, color=col, lw=.9); E.plot((T[z2] - 331) * 1e3, c(PG)[z2] * 1e9, color=col, lw=.9)
A.set_ylabel("$I_D$, 0.5 s average (µA)"); A.legend(frameon=False, fontsize=6); A.set_title("a  D2 test cycle (seed 0): slow drain current", loc="left")
B.set_ylabel("10 Hz amplitude of $I_D$ (nA)"); B.set_title("b  transconductance response", loc="left"); B.set_ylim(0, 1300)
Cc.set_ylabel("10 Hz amplitude of $I_G$ (nA)"); Cc.set_title("c  gate admittance response", loc="left")
D.set_ylabel("$I_G$ (nA)"); D.set_title("d  on state (t ≈ 259 s)", loc="left"); E.set_title("e  off state (t ≈ 331 s)", loc="left")
for a in (B, Cc): a.set_xlabel("t (s)")
D.set_xlabel("t − 259 s (ms)"); E.set_xlabel("t − 331 s (ms)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_d2_transfer.png")); fig.savefig(os.path.join(FIG, "fig6_d2_transfer.pdf")); plt.close(fig)
print("figures in", FIG, sorted(os.listdir(FIG)))
