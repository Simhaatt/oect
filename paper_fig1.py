"""Fig 1: device and model schematic."""
import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Ellipse
OUT = os.environ.get("OUT_DIR", "/home/claude/oect/run/out"); FIG = os.path.join(OUT, "paper_figs")
plt.rcParams.update({"font.size": 7.5, "savefig.dpi": 300})
fig = plt.figure(figsize=(7.1, 3.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 71); ax.set_ylim(0, 33); ax.axis("off")
C = dict(ch="#5b8bd6", el="#d9ecf7", gate="#9e9e9e", au="#e0b84a", ion="#d1495b", box="#f4f4f4", edge="#333333", kan="#1f4e9c", phys="#2a9d8f")

# ---------------- (a) device
ax.text(0.5, 31.6, "a", fontsize=10, weight="bold")
ax.add_patch(Rectangle((2, 4), 22, 1.2, color="#cccccc"))                       # substrate
ax.add_patch(Rectangle((2, 5.2), 4, 1.0, color=C["au"])); ax.add_patch(Rectangle((20, 5.2), 4, 1.0, color=C["au"]))
ax.text(4, 3.0, "S", ha="center", weight="bold"); ax.text(22, 3.0, "D", ha="center", weight="bold")
ax.add_patch(Rectangle((5, 5.2), 16, 1.6, color=C["ch"])); ax.text(13, 5.65, "polymer channel (holes + ions)", ha="center", color="white", fontsize=6.5)
ax.add_patch(FancyBboxPatch((5, 6.8), 16, 11, boxstyle="round,pad=0.2", color=C["el"])); ax.text(13, 16.4, "electrolyte", ha="center", color="#356a8a")
ax.add_patch(Rectangle((10, 17.6), 6, 1.4, color=C["gate"])); ax.text(13, 19.6, "G", ha="center", weight="bold")
for x in (8, 11, 14, 17):
    ax.add_patch(FancyArrowPatch((x, 10.6), (x, 7.4), arrowstyle="-|>", mutation_scale=7, color=C["ion"], lw=0.9))
    ax.add_patch(Ellipse((x, 11.2), 0.9, 0.9, color=C["ion"])); ax.text(x, 11.05, "+", ha="center", va="center", color="white", fontsize=6)
ax.text(13, 13.9, "cation uptake when $V_G$ rises\n→ de-doping, $I_D$ falls", ha="center", fontsize=6.5)
ax.text(13, 23.5, "$V_G(t)$, $V_D(t)$ applied\n$I_G(t)$, $I_D(t)$ measured", ha="center", fontsize=7)
ax.text(13, 26.8, "Organic electrochemical transistor", ha="center", weight="bold", fontsize=8)
ax.text(13, 0.8, "no measured current is fed back to the model", ha="center", fontsize=6.3, style="italic")

# ---------------- (b) model
ax.text(27.5, 31.6, "b", fontsize=10, weight="bold")
def box(x, y, w, h, txt, fc=C["box"], ec=C["edge"], fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arr(p, q, c=C["edge"]): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=c, lw=0.8))
box(28.5, 26.5, 8.5, 3.2, "$V_G(t)$, $V_D(t)$\n(zero-order hold)", fs=6.8)
box(39.5, 26.5, 11.5, 3.2, "effective gate voltage\n$u = V_G - \\alpha V_D$  (α learned)", fc="#fde9d9", fs=6.8)
arr((37.3, 28.1), (39.2, 28.1))
# branches
ys = [21.2, 17.4, 13.6, 9.8]; labs = ["5–10 ms", "0.2–0.3 s", "0.3–0.5 s", "2–6 s"]
for i, (y, lb) in enumerate(zip(ys, labs)):
    box(29.5, y, 21.0, 2.7, f"branch {i+1}:  $\\dot s_{i+1} = k_{i+1}(u,\\bar s)\\,[\\,s^{{eq}}_{i+1}(u) - s_{i+1}\\,]$   ({lb})", fs=6.0)
arr((47.0, 26.2), (47.0, 24.2))
ax.text(29.6, 24.9, "four parallel branches = ionic charge", ha="left", fontsize=6.4, style="italic")
ax.text(51.4, 15.8, "$s^{eq}$, $k$:\nKAN, MLP\nor closed\nform", fontsize=6.0, color=C["kan"], va="center")
# outputs
box(29.5, 2.8, 9.6, 5.8, "gate current\n$I_G$ = Σ$_i\\,C_i\\,\\dot s_i$ + $I_{leak}(u)$\n\ncharge conserved:\n∫($I_G - I_{leak}$)d$t$ = Σ$_i\\,C_i\\,\\Delta s_i$", fc="#e3f1ef", ec=C["phys"], fs=5.9)
box(40.4, 2.8, 15.2, 5.8, "drain current\n$I_D$ = $\\tilde V_D$($g_0$ + Σ$_i\\,g_{1,i}\\,\\bar s_i$) + $\\tilde V_D\\,\\mathcal{N}_{res}(\\bar s, u)$\n− $f(V_D)$ Σ$_i\\,C_i\\,\\dot s_i$\n\nBernards term + learned correction\n− ionic current reaching the drain", fc="#e3f1ef", ec=C["phys"], fs=5.9)
arr((34.3, 9.6), (34.3, 9.0)); arr((44.0, 9.6), (46.0, 9.0))
ax.text(42.5, 0.9, "exact exponential update per interval; trained on $I_D$ and $I_G$", ha="center", fontsize=6.2)
# right column: what each test checks
box(57.5, 21.5, 13, 8.2, "within range\n(held-out $V_D$)\n\nmetrics: R$^2$, NRMSE,\ntransient charge,\n$t_{50}$, $t_{90}$ of $I_G$", fs=6.3)
box(57.5, 12.2, 13, 8.2, "extrapolation\n$|V_D|$ = 0.4 V (trained ≤ 0.05)\nunseen $V_G$ step,\n± transfer-curve shape\n\nrobustness to\nassumed $V_G(t<0)$", fs=6.3)
box(57.5, 2.9, 13, 8.2, "other labs, 5 polymers\nChalmers p(g3TT-T2) + 3 more:\nadaptation, 10 Hz $g_m$\nTechnion P3HT: unseen\nscan rates and $V_D$\nngspice compact model", fs=6.0)
ax.text(64, 31.0, "tests", ha="center", weight="bold", fontsize=8)
fig.savefig(os.path.join(FIG, "fig1_schematic.png")); fig.savefig(os.path.join(FIG, "fig1_schematic.pdf")); print("ok")
