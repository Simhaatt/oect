"""Checks of d5_model: (1) transient equals oect_lib C1n on a synthetic sequence; (2) small-signal equals a time-domain sine simulation."""
import sys, pickle, numpy as np, torch; sys.path.insert(0, "/home/claude/oect/run"); sys.path.insert(0, "/home/claude/oect/run/d5")
import oect_lib as L
from d5_model import C1nPhys
torch.set_default_dtype(torch.float64)
N = "Compact closed-form norm K3 symshare (C1n)"
m = L.MODELS[N](); m.load_state_dict(torch.load("out/interp_c1nk3T/models/main_all_s0.pt")); sc = pickle.load(open("out/interp_c1nk3T/scaler.pkl", "rb"))
p = C1nPhys.from_oect(m, sc)
rng = np.random.default_rng(1); T = 600; dt = np.full(T, 2e-3); vg = np.repeat(rng.uniform(-0.2, 0.6, 6), 100); vd = np.full(T, -0.3)
s = dict(dt=dt, vg=vg, vd=vd, id=np.zeros(T), ig=np.zeros(T), t0=np.cumsum(dt), vg_init=0.1)
b = L.make_batch([s], sc); pid, pig = L.predict(m.float(), b, sc)
qid, qig = p.transient(torch.tensor(dt), torch.tensor(vg), torch.tensor(vd), 0.1)
print("transient max rel diff id, ig:", np.abs(pid[0] - qid.detach().numpy()).max() / np.ptp(pid[0]), np.abs(pig[0] - qig.detach().numpy()).max() / np.ptp(pig[0]))
# small signal vs time domain: V_G = 0.2 + 1e-4 sin(w t), steady start, last 5 periods, least-squares sine fit
for fq in (0.5, 5.0, 50.0):
    per = 1 / fq; n = 400; dt_ = per / n; Tt = int(30 * n); t = np.arange(1, Tt + 1) * dt_; amp = 1e-4
    vgt = 0.2 + amp * np.sin(2 * np.pi * fq * (t - dt_ / 2)); vdt = np.full(Tt, -0.3)
    i_d, i_g = p.transient(torch.full((Tt,), dt_), torch.tensor(vgt), torch.tensor(vdt), 0.2)
    sel = t > t[-1] - 5 * per; X = np.stack([np.sin(2 * np.pi * fq * t[sel]), np.cos(2 * np.pi * fq * t[sel]), np.ones(sel.sum())], 1)
    cd = np.linalg.lstsq(X, i_d.detach().numpy()[sel], rcond=None)[0]; cg = np.linalg.lstsq(X, i_g.detach().numpy()[sel], rcond=None)[0]
    zd, zg = p.small_signal(0.2, -0.3, [fq], vac=amp)
    # sin -> amplitude a, cos -> b: complex amplitude a + j b (phasor of sin reference)
    print(f"f={fq}: |id| td {np.hypot(*cd[:2]):.4e} ss {abs(complex(zd[0])):.4e}  |ig| td {np.hypot(*cg[:2]):.4e} ss {abs(complex(zg[0])):.4e}  phase id td {np.degrees(np.arctan2(cd[1], cd[0])):.2f} ss {np.degrees(np.angle(complex(zd[0]))):.2f}")
