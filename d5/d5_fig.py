"""Figure S-D5: compact model on the Cambridge PEDOT:PSS device set (Bisquert & Keene 2025)."""
import sys, numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/claude/oect/run/d5"); sys.argv = ["x"]
exec(open("/home/claude/oect/run/d5/d5_fit.py").read().split("N = \"Compact")[0])
from d5_model import C1nPhys
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 5.8})
ck = torch.load("/home/claude/oect/run/out/d5/d5_L2.pt"); p = C1nPhys(K=ck["K"], ID0=ck["ID0"], IG0=ck["IG0"]); p.load_state_dict(ck["state"])
def dev_model(dev):
    Lum, Wum = GEO[dev]; a, b = scales(Lum, Wum); a0, b0 = scales(800, 100); q = C1nPhys(K=p.K, ID0=p.ID0 * a / a0, IG0=p.IG0 * b / b0); q.load_state_dict(p.state_dict()); return q
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4)); ax = ax.ravel()
for vd, c in ((0.1, "#1f4e9c"), (0.6, "#c0392b")):
    f, mid, mig = ac("L800W100", vd); zd, zg = p.small_signal(VG_AC, vd, f, vac=VAC); qd, qg = p.small_signal(VG_AC, vd, f, vac=VAC, quasi_static=True)
    lab = "train" if vd == 0.1 else "test"
    ax[0].loglog(f, mid * 1e6, "o", color=c, ms=3, label=f"$|i_d|$, $V_D$ = {vd} V ({lab})"); ax[0].loglog(f, zd.abs().detach() * 1e6, "-", color=c, lw=1)
    ax[1].loglog(f, mig * 1e6, "s", color=c, ms=3, label=f"$|i_g|$, $V_D$ = {vd} V ({lab})"); ax[1].loglog(f, zg.abs().detach() * 1e6, "-", color=c, lw=1); ax[1].loglog(f, qg.abs().detach() * 1e6, ":", color=c, lw=1)
ax[0].set_title("a  800 × 100 µm: drain", loc="left"); ax[1].set_title("b  gate (dotted: quasi-static)", loc="left")
cols = {"L100W100": "#555555", "L100W200": "#2a9d8f", "L100W400": "#0b6e4f", "L200W100": "#e08e0b", "L400W100": "#8e44ad"}
for dev, c in cols.items():
    q = dev_model(dev); f, mid, mig = ac(dev, 0.1); zd, zg = q.small_signal(VG_AC, 0.1, f, vac=VAC)
    ax[2].loglog(f, mid * 1e6, "o", color=c, ms=2.5); ax[2].loglog(f, zd.abs().detach() * 1e6, "-", color=c, lw=0.9, label=dev.replace("L", "L ").replace("W", ", W "))
    ax[3].loglog(f, mig * 1e6, "s", color=c, ms=2.5); ax[3].loglog(f, zg.abs().detach() * 1e6, "-", color=c, lw=0.9)
ax[2].set_title("c  other channels (scaled): drain", loc="left"); ax[3].set_title("d  other channels: gate", loc="left")
for a_ in ax[:4]: a_.set_xlabel("f (Hz)"); a_.set_ylabel("µA")
ax[0].legend(frameon=False); ax[1].legend(frameon=False); ax[2].legend(frameon=False, fontsize=5)
for j, vd in enumerate((0.1, 0.6)):
    sw = sweep(vd); i_d, i_g = p.transient(sw["dt"], sw["vg"], sw["vd"], sw["vg0"])
    ax[4 + j].plot(sw["vg"], sw["id"] * 1e3, "k.", ms=1.5, label="measured"); ax[4 + j].plot(sw["vg"], i_d.detach() * 1e3, "-", color="#1f4e9c" if vd == 0.1 else "#c0392b", lw=1, label="model")
    ax[4 + j].set_xlabel("$V_G$ (V)"); ax[4 + j].set_ylabel("$I_D$ (mA)"); ax[4 + j].set_title(("e  sweep, $V_D$ = 0.1 V (train)" if vd == 0.1 else "f  sweep, $V_D$ = 0.6 V (test)"), loc="left")
ax[4].legend(frameon=False)
fig.tight_layout(); fig.savefig("/home/claude/oect/run/out/paper_figs_v4/figS_d5.pdf"); fig.savefig("/home/claude/oect/run/out/paper_figs_v4/figS_d5.png", dpi=150); print("ok")
