"""Fig 11: three more polymers (D4)."""
import os, glob, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "/home/claude/oect/run/out"; FIG = os.path.join(OUT, "paper_figs")
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
st = {}
for p in glob.glob(os.path.join(OUT, "d4*", "preds.pkl")): st.update(pickle.load(open(p, "rb")))
def mav(x, k): ker = np.ones(k) / k; return np.convolve(x, ker, "same") / np.convolve(np.ones_like(x), ker, "same")
def dc_amp(x, k): dc = mav(x, k); return dc, np.sqrt(2 * mav((x - dc) ** 2, 5 * k))   # amplitude: 0.5 s window
DEV = [("Fig.S08", "p(g42T-T)"), ("Fig.S09", "PEDOT:PSS"), ("Fig.S12", "p(gNDI-gT2), p regime"), ("Fig.S13", "p(gNDI-gT2), n regime")]
MOD = [("HybridODE-KAN 4b Veff (v3) | L2", "Hybrid KAN ($V_\\mathrm{eff}$), D1-pretrained", "#1f4e9c"), ("Bernards-hybrid KAN 4b (v4) | L2", "BH, D1-pretrained", "#c0392b"),
       ("GRU (B4) | GRU", "GRU", "#4d4d4d")]
fig, ax = plt.subplots(3, 4, figsize=(7.1, 5.2))
for j, (dev, lab) in enumerate(DEV):
    for i, (mk, ml, col) in enumerate([("meas", "measured", "k")] + MOD):
        recs = sorted([(k, v) for k, v in st.items() if k[2] == dev and k[3] == 0 and (mk == "meas" and k[1] == MOD[0][0] or k[1] == mk)], key=lambda x: x[0][-1])
        if not recs: continue
        vg, a, b_, c = [], [], [], []
        for k, v in recs:
            kk = int(round(0.1 / np.median(v["dt"]))); bn = v["burn"]
            src_d, src_g = (v["id"], v["ig"]) if mk == "meas" else (v["pid"], v["pig"])
            d0, a0 = dc_amp(src_d, kk); _, g0 = dc_amp(src_g, kk); vs = mav(v["vg"], kk)
            vg.append(vs[bn:]); a.append(d0[bn:]); b_.append(a0[bn:]); c.append(g0[bn:])
        vg, a, b_, c = map(np.concatenate, (vg, a, b_, c))
        lw = 1.6 if mk == "meas" else 0.9
        ax[0, j].plot(vg, a * 1e6, color=col, lw=lw, label=ml); ax[1, j].plot(vg, b_ * 1e9, color=col, lw=lw); ax[2, j].plot(vg, c * 1e9, color=col, lw=lw)
    ax[0, j].set_title(lab, loc="left"); ax[2, j].set_xlabel("$V_{G}$ (V)")
ax[0, 0].set_ylabel("slow $I_D$ (µA)"); ax[1, 0].set_ylabel("10 Hz $|I_D|$ (nA)"); ax[2, 0].set_ylabel("10 Hz $|I_G|$ (nA)")
ax[0, 0].legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig11_d4.pdf")); fig.savefig(os.path.join(FIG, "fig11_d4.png"), dpi=150); print("ok")
