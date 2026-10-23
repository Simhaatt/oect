"""Figures for the gate-step anchor (fig9) and the P3HT device (fig10)."""
import os, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "/home/claude/oect/run/out"; FIG = os.path.join(OUT, "paper_figs_v4"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.3, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
def load(stages):
    st = {}
    for s in stages:
        p = os.path.join(OUT, s, "preds.pkl")
        if os.path.exists(p): st.update(pickle.load(open(p, "rb")))
    return st
BH, GRU, VE, C1, B7, C2 = "Bernards-hybrid KAN 4b (v4)", "GRU (B4)", "HybridODE-KAN 4b Veff (v3)", "Compact closed-form 4b Veff (C1)", "Diffusion-type (B7)", "Compact Bernards 4b (C2)"
LAB = {BH: "Bernards hybrid (BH)", GRU: "GRU", VE: "Hybrid KAN ($V_\\mathrm{eff}$)", C1: "Compact C1", B7: "Diffusion model", C2: "Compact C2",
       "HybridODE-MLP 4b Veff (v3)": "Hybrid MLP ($V_\\mathrm{eff}$)", "HybridODE-KAN 4-branch (var.)": "Hybrid KAN (free $V_D$)", "Bernards-type (B1)": "Bernards-type"}
CF = "Compact closed-form norm K3 symshare (C1n)"; LAB[CF] = "Compact C1s (final)"
COL = {CF: "#0b6e4f", BH: "#c0392b", GRU: "#4d4d4d", VE: "#1f4e9c", C1: "#e08e0b", B7: "#2a9d8f", C2: "#8e44ad"}

# ---------------- fig 9: gate step to 0.5 V
A = load(["extT", "extT2", "extT3"]); N = load(["ext"] + [f"ext{i}" for i in range(2, 8)])
S = pd.read_csv(os.path.join(OUT, "extT_metrics_per_traj.csv"))
import metrics2 as M2
C2S = "Compact Bernards sym (C2s)"; LAB[C2S] = "Compact C2s"; COL[C2S] = "#8e44ad"
S = S[~S.model.isin([C1, B7, C2])]                     # closed-form baselines: polished protocol (revision 3), seed 0
for tag_, stg, mods in (("no anchor", "extkN", [CF]), ("anchor", "extTkN", [CF]), ("no anchor", "extkPb", [C1, B7, C2S]), ("anchor", "extTkPb", [C1, B7, C2S])):
    st_ = {k: v for k, v in M2.load(stg).items() if k[1] in mods and k[3] == 0}; T_ = M2.G["step_table"](st_, "x").merge(M2.extra_metrics(st_), on=["model", "seed", "traj"]); T_["protocol"] = tag_
    S = pd.concat([S, T_], ignore_index=True)
fig = plt.figure(figsize=(7.1, 5.0)); gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.42)
for j, tr in enumerate(["D1_Vd-0.05", "D1_Vd+0.40"]):
    ax = fig.add_subplot(gs[0, j]); axg = fig.add_subplot(gs[1, j])
    for (st, mn, ls) in [(N, VE, "--"), (A, GRU, "-"), (A, BH, "-")]:
        v = st[("ext", mn, 0, 0, "normal", tr)]; t = v["t0"]; m = t >= 5; tau = t[m] - 5 + 2.5e-4
        if mn == VE:
            ax.semilogx(tau, v["id"][m] * 1e3, "k", lw=1.8, label="measured"); axg.semilogx(tau, v["ig"][m] * 1e6, "k", lw=1.8)
        lab = LAB[mn] + (" (no anchor)" if st is N else " + anchor")
        ax.semilogx(tau, v["pid"][m] * 1e3, ls, color=COL[mn], lw=1, label=lab); axg.semilogx(tau, v["pig"][m] * 1e6, ls, color=COL[mn], lw=1)
    ax.set_title(f"{'ab'[j]}  $V_D$ = {tr.split('Vd')[1]} V, unseen 0.5 V step", loc="left"); ax.set_ylabel("$I_D$ (mA)")
    axg.set_ylabel("$I_G$ (µA)"); axg.set_xlabel("time after step (s)"); axg.set_ylim(-80, 650)
    if j == 0: ax.legend(frameon=False, loc="upper left", fontsize=5.6)
models = [BH, C2S, B7, GRU, VE, C1, CF]
for r, (met, ylab, ttl) in enumerate([("NRMSE_timew_id", "$I_D$ NRMSE, time-weighted (%)", "c  0.5 V step: $I_D$"), ("charge_err_pct", "step charge error (%)", "d  0.5 V step: gate charge")]):
    ax = fig.add_subplot(gs[r, 2]); med = S.groupby(["model", "protocol"])[met].median(); x = np.arange(len(models))
    ax.bar(x - 0.2, [med.get((m, "no anchor"), np.nan) for m in models], 0.38, color="#c8c8c8", label="no anchor")
    ax.bar(x + 0.2, [med.get((m, "anchor"), np.nan) for m in models], 0.38, color=[COL[m] for m in models], label="+ transfer-curve anchor")
    ax.set_xticks(x); ax.set_xticklabels([LAB[m] for m in models], rotation=35, ha="right", fontsize=6); ax.set_yscale("log")
    ax.set_ylabel(ylab); ax.set_title(ttl, loc="left")
    if r == 0: ax.legend(frameon=False, fontsize=6)
fig.savefig(os.path.join(FIG, "fig9_gatestep.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig9_gatestep.png"), bbox_inches="tight", dpi=150)

# ---------------- fig 10: P3HT
P = load(["p3rate", "p3vd"]); D = pd.read_csv(os.path.join(OUT, "p3_metrics_per_traj.csv")); D = D[D.split == "test"]
Pf = load(["p3rate_c1nk3"]); P.update({("p3rate",) + k[1:]: v for k, v in Pf.items() if k[0] == "p3rate_c1nk3"})
D = D[~D.model.isin([C1, C2, B7, "Bernards-type (B1)", "Compact Bernards 4b no-DL (C2n)"])]   # closed-form baselines: polished protocol
for pr_, stg in (("p3rate", "p3rate_c1nk3"), ("p3vd", "p3vd_c1nk3"), ("p3rate", "p3ratePb"), ("p3vd", "p3vdPb")):
    t_ = M2.d3_table(stg); t_ = t_[t_.model != "Compact tied-G norm K3 symshare (C1tn)"]; t_["protocol"] = pr_; D = pd.concat([D, t_], ignore_index=True)
fig = plt.figure(figsize=(7.1, 4.6)); gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.6)
tr = "D3C_Vd+0.05_r135"
for i, q in enumerate(["id", "ig"]):
    ax = fig.add_subplot(gs[i, 0:2] if False else gs[i, 0])
    for mn in [BH, CF, GRU]:
        v = P[("p3rate", mn, "C", 0, "normal", tr)]; m = v["mask"]; sc = 1e6 if q == "id" else 1e9
        if mn == BH: ax.plot(v["vg"][m], v[q][m] * sc, "k", lw=1.6, label="measured")
        ax.plot(v["vg"][m], v["p" + q][m] * sc, color=COL[mn], lw=0.9, label=LAB[mn])
    ax.set_xlabel("$V_G$ (V)"); ax.set_ylabel("$I_D$ (µA)" if q == "id" else "$I_G$ (nA)")
    ax.set_title(("a  " if q == "id" else "b  ") + "135 mV/s (unseen)", loc="left")
    if q == "id": ax.legend(frameon=False, loc="upper right")
for k, (pr, title) in enumerate([("p3rate", "c  scan rate: train 17, 34 mV/s; test 68, 135 mV/s"), ("p3vd", "d  drain bias: train |$V_D$| ≤ 0.10 V; test 0.15, 0.20 V")]):
    ax = fig.add_subplot(gs[k, 1:])
    g = D[D.protocol == pr].groupby("model")[["R2_id", "R2_ig"]].median()
    g = g.loc[[m for m in LAB if m in g.index]]
    x = np.arange(len(g)); ax.bar(x - 0.2, g.R2_id.clip(lower=-0.5), 0.38, color="#1f4e9c", label="$I_D$"); ax.bar(x + 0.2, g.R2_ig.clip(lower=-0.5), 0.38, color="#e08e0b", label="$I_G$")
    ax.set_xticks(x); ax.set_xticklabels([LAB[m] for m in g.index], rotation=30, ha="right", fontsize=6); ax.set_ylim(-0.5, 1.02); ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("test R$^2$ (median)"); ax.set_title(title, loc="left")
    if k == 0: ax.legend(frameon=False, ncol=2, loc="lower left")
fig.savefig(os.path.join(FIG, "fig10_p3ht.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig10_p3ht.png"), bbox_inches="tight", dpi=150)
print("ok")
