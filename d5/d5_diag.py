import sys, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/claude/oect/run/d5"); sys.argv = ["x"]
exec(open("/home/claude/oect/run/d5/d5_fit.py").read().split("N = \"Compact")[0])
from d5_model import C1nPhys
ck = torch.load("/home/claude/oect/run/out/d5/d5_L2.pt"); p = C1nPhys(K=ck["K"], ID0=ck["ID0"], IG0=ck["IG0"]); p.load_state_dict(ck["state"])
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for j, vd in enumerate((0.1, 0.6)):
    sw = sweep(vd); i_d, i_g = p.transient(sw["dt"], sw["vg"], sw["vd"], sw["vg0"]); t = np.cumsum(sw["dt"].numpy())
    ax[j, 0].plot(sw["vg"], sw["id"] * 1e3, "k.", ms=2); ax[j, 0].plot(sw["vg"], i_d.detach() * 1e3, "r-"); ax[j, 0].set_title(f"I_D sweep V_D={vd}")
    ax[j, 1].plot(t, sw["ig"] * 1e6, "k.", ms=2); ax[j, 1].plot(t, i_g.detach() * 1e6, "r-"); ax[j, 1].set_title("I_G (uA) vs t")
    f, mid, mig = ac("L800W100", vd); zd, zg = p.small_signal(VG_AC, vd, f, vac=VAC)
    ax[j, 2].loglog(f, mid * 1e6, "ko"); ax[j, 2].loglog(f, zd.abs().detach() * 1e6, "r-"); ax[j, 2].loglog(f, mig * 1e6, "bs"); ax[j, 2].loglog(f, zg.abs().detach() * 1e6, "b-")
fig.tight_layout(); fig.savefig("/home/claude/oect/run/out/d5/diag_L2.png", dpi=80)
print({k: v.detach().numpy().round(3).tolist() for k, v in p.state_dict().items()})
