"""SPICE implementation and compact-model quality checks for C1 and C2 (trained on all D1 records, seed 0)."""
import os, pickle, json, time, subprocess, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import oect_lib as L, compact_spice as CS
SP = os.path.join(L.OUT_DIR, os.environ.get("SPDIR", "spice2")); os.makedirs(SP, exist_ok=True)
MOD = {"c1": ("Compact closed-form 4b Veff (C1)", "interpC1"), "c1s": ("Compact closed-form sym (C1s)", "interpC1sT"), "c2s": ("Compact Bernards sym (C2s)", "interpC2sT"), "c1sk3": ("Compact closed-form sym K3 (C1s)", "interp_c1sk3T"), "c1sk3s": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sT"), "c1sk3sN": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sNT"), "c1sk3sP": ("Compact closed-form sym K3 symshare (C1s)", "interp_c1sk3sPT")}
if os.environ.get('MODS'): MOD = {k: v for k, v in MOD.items() if k in os.environ['MODS'].split(',')}
def load(tag):
    name, st = MOD[tag]; m = L.MODELS[name](); m.load_state_dict(torch.load(os.path.join(L.OUT_DIR, st, "models", "main_all_s0.pt"))); m.eval()
    return m, pickle.load(open(os.path.join(L.OUT_DIR, st, "scaler.pkl"), "rb"))
def ngspice(net, name):
    p = os.path.join(SP, name + ".cir"); open(p, "w").write(net); t0 = time.time()
    r = subprocess.run(["ngspice", "-b", p], capture_output=True, text=True, timeout=1200, cwd=SP)
    el = time.time() - t0; ok = os.path.exists(os.path.join(SP, name + ".dat")) and r.returncode == 0
    warn = sum(1 for l in (r.stdout + r.stderr).splitlines() if "rror" in l or "onvergence" in l or "timestep too small" in l)
    return (np.loadtxt(os.path.join(SP, name + ".dat")) if ok else None), el, warn, r
def interval_means(t, y, t0, te):
    cum = np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))]); a, b = np.clip(t0, 0, t[-1]), np.clip(te, 0, t[-1])
    return (np.interp(b, t, cum) - np.interp(a, t, cum)) / np.maximum(b - a, 1e-12), b > a + 1e-9
R = {}
for tag in MOD:
    m, sc = load(tag); p = CS.params(m, sc); json.dump(p, open(os.path.join(SP, f"oect_{tag}_params.json"), "w"), indent=1)
    open(os.path.join(SP, f"oect_{tag}.lib"), "w").write(CS.subckt(p, f"oect_{tag}")); open(os.path.join(SP, f"oect_{tag}.va"), "w").write(CS.veriloga(p, f"oect_{tag}"))
    rows = []
    # ---- 1. transient check against PyTorch on the six D1 records, and run time
    for tid in L.D1_IDS:
        s = L.SEQ[tid]; vd = float(s["vd"][0])
        net = f"""* {tag} {tid}
.include oect_{tag}.lib
Vg g 0 PWL(0 {L.VG0} 1u 0.3 5 0.3 5.000001 0.5 10 0.5)
Vd d 0 DC {vd}
X1 d g 0 oect_{tag}
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 0.1m 10 0 2m
.control
run
wrdata {tag}_{tid}.dat i(Vg) i(Vd)
.endc
.end
"""
        o, el, warn, _ = ngspice(net, f"{tag}_{tid}")
        t = o[:, 0]; ig, idd = -o[:, 1], -o[:, 3]
        b = L.make_batch([s], sc); t1 = time.time(); pid, pig = L.predict(m, b, sc); tp = time.time() - t1
        mi, ok = interval_means(t, idd, s["t0"], s["t0"] + s["dt"]); mg, _ = interval_means(t, ig, s["t0"], s["t0"] + s["dt"])
        nr = lambda a_, b_: 100 * np.sqrt(np.mean((a_[ok] - b_[ok]) ** 2)) / np.ptp(b_[ok])
        r2 = lambda y, q: 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(dict(model=tag, traj=tid, spice_vs_torch_id_pct=nr(mi, pid[0]), spice_vs_torch_ig_pct=nr(mg, pig[0]),
                         R2_id_meas=r2(s["id"][ok], mi[ok]), R2_ig_meas=r2(s["ig"][ok], mg[ok]), spice_s=el, spice_points=len(t), torch_s=tp, warnings=warn))
    # ---- 2. time-step independence (record Vd = -0.05 V)
    s = L.SEQ["D1_Vd-0.05"]; ts = {}
    for mx in ["5m", "1m", "0.2m", "0.05m"]:
        net = f"""* {tag} step {mx}
.include oect_{tag}.lib
Vg g 0 PWL(0 {L.VG0} 1u 0.3 5 0.3 5.000001 0.5 10 0.5)
Vd d 0 DC -0.05
X1 d g 0 oect_{tag}
.options reltol=1e-4 abstol=1e-15 method=gear
.tran 0.05m 10 0 {mx}
.control
run
wrdata {tag}_step{mx}.dat i(Vg) i(Vd)
.endc
.end
"""
        o, el, warn, _ = ngspice(net, f"{tag}_step{mx}")
        mi, ok = interval_means(o[:, 0], -o[:, 3], s["t0"], s["t0"] + s["dt"]); mg, _ = interval_means(o[:, 0], -o[:, 1], s["t0"], s["t0"] + s["dt"])
        ts[mx] = (mi, mg, ok, el, len(o))
    ref = ts["0.05m"]
    step = [dict(model=tag, max_step=k, d_id_pct=100 * np.sqrt(np.mean((v[0][v[2]] - ref[0][v[2]]) ** 2)) / np.ptp(ref[0][v[2]]),
                 d_ig_pct=100 * np.sqrt(np.mean((v[1][v[2]] - ref[1][v[2]]) ** 2)) / np.ptp(ref[1][v[2]]), seconds=v[3], points=v[4]) for k, v in ts.items()]
    # ---- 3. Gummel symmetry test: V_S = -Vx, V_D = +Vx, gate fixed relative to ground
    gst = []
    for vg in [0.1, 0.3, 0.5]:
        net = f"""* {tag} GST
.include oect_{tag}.lib
Vg g 0 DC {vg}
Vx d 0 DC 0
Ex s 0 d 0 -1
X1 d g s oect_{tag}
.options reltol=1e-6 abstol=1e-16
.dc Vx -0.1 0.1 0.0005
.control
run
wrdata {tag}_gst{vg}.dat i(Vx)
.endc
.end
"""
        o, el, warn, _ = ngspice(net, f"{tag}_gst{vg}")
        vx, ix = o[:, 0], -o[:, 1]; h = vx[1] - vx[0]
        d1, d2, d3 = np.gradient(ix, h), np.gradient(np.gradient(ix, h), h), np.gradient(np.gradient(np.gradient(ix, h), h), h)
        odd_err = np.max(np.abs(ix + ix[::-1])) / np.max(np.abs(ix))
        mid = len(vx) // 2
        gst.append(dict(model=tag, vg=vg, odd_symmetry_err_pct=100 * odd_err, d2_at0_rel=float(d2[mid] * 0.1 / max(abs(d1[mid]), 1e-30)),
                        max_jump_d3_rel=float(np.max(np.abs(np.diff(d3[5:-5]))) / (np.max(np.abs(d3[5:-5])) + 1e-30)), warnings=warn))
        R.setdefault("gst_curves", {})[(tag, vg)] = (vx, ix, d1, d2, d3)
    # ---- 4. DC convergence over a wide grid, and smooth derivatives
    net = f"""* {tag} DC grid
.include oect_{tag}.lib
Vg g 0 DC 0
Vd d 0 DC 0
X1 d g 0 oect_{tag}
.options reltol=1e-4
.dc Vg -0.3 0.8 0.005 Vd -0.6 0.6 0.05
.control
run
wrdata {tag}_dcgrid.dat i(Vd) i(Vg) v(X1.x0)
.endc
.end
"""
    o, el, warn, r = ngspice(net, f"{tag}_dcgrid")
    n_exp = len(np.arange(-0.3, 0.8 + 1e-9, 0.005)) * len(np.arange(-0.6, 0.6 + 1e-9, 0.05))
    dc = dict(model=tag, points_expected=n_exp, points_returned=0 if o is None else len(o), finite=0 if o is None else int(np.isfinite(o).all(1).sum()), warnings=warn, seconds=el)
    # smoothness: gm, gds and gate capacitance from the steady-state model (PyTorch, float64 finite differences)
    m64 = L.MODELS[MOD[tag][0]](); m64.load_state_dict(m.state_dict()); m64 = m64.double(); m64.qdir = getattr(m, "qdir", 1.0)
    def ss(vg, vd):
        vg = np.atleast_1d(vg).astype(float); vd = np.broadcast_to(vd, vg.shape).astype(float)
        bb = dict(vgn=torch.tensor((vg - sc.vg_c) / sc.vg_r)[:, None], vdn=torch.tensor(vd / sc.vd_r)[:, None], vd=torch.tensor(vd)[:, None],
                  dt=torch.full((len(vg), 1), 1e-3, dtype=torch.float64), vg_init_n=torch.tensor((vg - sc.vg_c) / sc.vg_r), vg_r=torch.tensor(sc.vg_r, dtype=torch.float64),
                  vd_s=torch.tensor(getattr(sc, "vd_s", 1.0), dtype=torch.float64))
        with torch.no_grad():
            o_ = m64(bb, return_state=True)
        S = o_["s"][:, 0].numpy(); C = np.ones(S.shape[1]) if m64.kind.startswith("bh") else np.exp(m64.log_C.detach().numpy())
        return o_["id"][:, 0].numpy() * sc.id_s, (S * C).sum(1) * sc.ig_s
    vgs = np.linspace(-0.2, 0.7, 901); h = vgs[1] - vgs[0]; sm = []
    for vd in [-0.4, -0.05, 0.05, 0.4]:
        idd, qg = ss(vgs, vd); gm = np.gradient(idd, h); cgg = np.gradient(qg, h); gds = (ss(vgs, vd + 1e-4)[0] - ss(vgs, vd - 1e-4)[0]) / 2e-4
        jump = lambda y: float(np.max(np.abs(np.diff(np.gradient(y, h)))) / (np.max(np.abs(np.gradient(y, h))) + 1e-30))
        sm.append(dict(model=tag, vd=vd, gm_max_S=float(np.max(np.abs(gm))), cgg_max_F=float(np.max(np.abs(cgg))), cgg_min_F=float(np.min(cgg)),
                       max_rel_step_dgm=jump(gm), max_rel_step_dcgg=jump(cgg), gds_min_S=float(gds.min())))
        R.setdefault("smooth", {})[(tag, vd)] = (vgs, idd, gm, cgg, gds)
    # ---- 5. AC analysis: small-signal transadmittance and gate admittance vs frequency at three operating points
    ac = []
    for vg in [0.1, 0.3, 0.5]:
        net = f"""* {tag} AC
.include oect_{tag}.lib
Vg g 0 DC {vg} AC 1
Vd d 0 DC -0.05
X1 d g 0 oect_{tag}
.ac dec 20 1m 1k
.control
run
wrdata {tag}_ac{vg}.dat i(Vd) i(Vg)
.endc
.end
"""
        o, el, warn, _ = ngspice(net, f"{tag}_ac{vg}")
        f = o[:, 0]; yd = o[:, 1] + 1j * o[:, 2]; yg = o[:, 4] + 1j * o[:, 5]
        R.setdefault("ac", {})[(tag, vg)] = (f, -yd, -yg)
        i10 = np.argmin(np.abs(f - 10)); i0 = 0
        ac.append(dict(model=tag, vg=vg, gm_dc_S=float(abs(yd[i0])), gm_10Hz_S=float(abs(yd[i10])), C_10Hz_F=float(np.imag(-yg[i10]) / (2 * np.pi * 10)),
                       f_3dB_gm_Hz=float(f[np.argmax(np.abs(yd) < abs(yd[i0]) / np.sqrt(2))]) if np.any(np.abs(yd) < abs(yd[i0]) / np.sqrt(2)) else np.nan, warnings=warn))
    R[tag] = dict(tran=pd.DataFrame(rows), step=pd.DataFrame(step), gst=pd.DataFrame(gst), dc=dc, smooth=pd.DataFrame(sm), ac=pd.DataFrame(ac))
pd.set_option("display.width", 250)
for tag in MOD:
    for k in ["tran", "step", "gst", "smooth", "ac"]:
        R[tag][k].to_csv(os.path.join(SP, f"{tag}_{k}.csv"), index=False); print(f"\n== {tag} {k}\n", R[tag][k].round(5).to_string())
    print("\n== dc grid", R[tag]["dc"])
pickle.dump({k: v for k, v in R.items() if k in ("gst_curves", "smooth", "ac")}, open(os.path.join(SP, "qa_curves.pkl"), "wb"))
json.dump({t: R[t]["dc"] for t in MOD}, open(os.path.join(SP, "dc_grid.json"), "w"), indent=1)
