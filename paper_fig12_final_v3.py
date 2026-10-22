"""Fig. 12: circuit-model checks of the symmetric compact model C1s."""
import os, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SP = "/home/claude/oect/run/out/spice3"; SP2 = "/home/claude/oect/run/out/spice2"; FIG = "/home/claude/oect/run/out/paper_figs_v3"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
G = {**pickle.load(open(os.path.join(SP2, "gst_curves.pkl"), "rb")), **pickle.load(open(os.path.join(SP, "gst_curves.pkl"), "rb"))}; Q = pickle.load(open(os.path.join(SP, "qa_curves.pkl"), "rb")); A = pickle.load(open(os.path.join(SP, "d2_ac.pkl"), "rb"))
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4)); ax = ax.ravel()
for tag, col, lab in [("C1", "#e08e0b", "C1 (α = 0.44, learned)"), ("C1sK3sP", "#1f4e9c", "C1s (α = 1/2)")]:
    for vg, ls in [(0.1, ":"), (0.3, "--"), (0.5, "-")]:
        v, D = G[(tag, vg)]; I = D[0]
        ax[0].plot(v * 1e3, 100 * (I + I[::-1]) / 2 / np.abs(I).max(), ls, color=col, lw=1, label=f"{lab}, $V_G$ = {vg} V" if tag == "C1" or vg == 0.5 else None)
ax[0].axvline(0, color="k", lw=0.4); ax[0].set_xlabel("$V_x$ (mV)  [$V_D = V_x$, $V_S = -V_x$]"); ax[0].set_ylabel("even part of $I_x$ (% of max)"); ax[0].legend(frameon=False, fontsize=5); ax[0].set_title("a  Gummel symmetry test", loc="left")
for vd, ls in [(-0.05, "-"), (-0.4, "--")]:
    vgs, idd, gm, cgg, gds = Q["smooth"][("c1sk3sP", vd)]
    ax[1].plot(vgs, np.abs(gm) * 1e3, ls, color="#1f4e9c", lw=1, label=f"$|g_m|$, $V_D$ = {vd} V"); ax[1].plot(vgs, gds * 1e3, ls, color="#c0392b", lw=1, label=f"$g_{{ds}}$, $V_D$ = {vd} V")
    ax[2].plot(vgs, cgg * 1e6, ls, color="#2a9d8f", lw=1, label=f"$V_D$ = {vd} V")
ax[1].set_xlabel("$V_G$ (V)"); ax[1].set_ylabel("mS"); ax[1].legend(frameon=False, fontsize=5); ax[1].set_title("b  steady-state conductances", loc="left")
ax[2].set_xlabel("$V_G$ (V)"); ax[2].set_ylabel("$C_{gg}$ (µF)"); ax[2].legend(frameon=False); ax[2].set_title("c  quasi-static gate capacitance", loc="left")
for vg, c in [(0.1, "#a6c8ff"), (0.3, "#5b8bd6"), (0.5, "#1f4e9c")]:
    f, yd, yg = Q["ac"][("c1sk3sP", vg)]
    ax[3].loglog(f, np.abs(yd) * 1e3, color=c, lw=1, label=f"$|Y_{{21}}|$, $V_G$ = {vg} V"); ax[3].loglog(f, np.abs(yg) * 1e3, ":", color=c, lw=1)
ax[3].set_xlabel("f (Hz)"); ax[3].set_ylabel("mS"); ax[3].legend(frameon=False, fontsize=5); ax[3].set_title("d  .ac, $V_D$ = −0.05 V (dotted: $|Y_{11}|$)", loc="left")
M = A["meas"]["c1sk3sP"]; S = A["spice"]["c1sk3sP"]
ax[4].plot(M["vg"], M["ad"] * 1e6, ".", color="#bbbbbb", ms=0.5, label="measured $|g_m|$ (10 Hz)")
ax[4].plot(S.vg, S.gm_spice * 1e6, "--", color="#1f4e9c", lw=1.0, label="C1s, D2 fit without AC loss")
Sa = A["spice"]["c1sk3sPacft"]; ax[4].plot(Sa.vg, Sa.gm_spice * 1e6, color="#1f4e9c", lw=1.2, label="C1s, D2 fit with AC loss")
ax4b = ax[4].twinx(); ax4b.plot(M["vg"], M["ag"] * 1e6, ".", color="#f2c9a0", ms=0.5); ax4b.plot(S.vg, S.yg_spice * 1e6, "--", color="#e08e0b", lw=1.0); ax4b.plot(Sa.vg, Sa.yg_spice * 1e6, color="#e08e0b", lw=1.2)
ax4b.set_ylabel("$|Y_{11}|$ (µS), orange", fontsize=6.5); ax4b.spines["top"].set_visible(False)
ax[4].set_xlabel("$V_G$ (V)"); ax[4].set_ylabel("$|g_m|$ (µS), blue"); ax[4].legend(frameon=False, fontsize=4.6, loc="upper right", bbox_to_anchor=(1.03, 0.58)); ax[4].set_title("e  D2 at 10 Hz: measured vs ngspice .ac", loc="left")
for tag, col in [("c1sk3sP", "#1f4e9c")]:
    st = pd.read_csv(os.path.join(SP, f"{tag}_step.csv")); st = st[st.max_step != "0.05m"]
    ms = st.max_step.str.replace("m", "").astype(float)
    ax[5].loglog(ms, st.d_id_pct, "o-", color=col, ms=3, lw=1, label="C1s: $I_D$"); ax[5].loglog(ms, st.d_ig_pct, "s--", color=col, ms=3, lw=1, label="C1s: $I_G$")
ax[5].set_xticks([0.2, 1, 5]); ax[5].set_xticklabels(["0.2", "1", "5"]); ax[5].minorticks_off(); ax[5].set_xlabel("maximum time step (ms)"); ax[5].set_ylabel("NRMSE vs 0.05 ms step (%)"); ax[5].legend(frameon=False, fontsize=5); ax[5].set_title("f  time-step convergence", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig12_compactqa.pdf")); fig.savefig(os.path.join(FIG, "fig12_compactqa.png"), dpi=150); print("ok")
