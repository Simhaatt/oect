"""Metrics, statistics, figures and report from saved predictions.  python analysis.py [OUT_DIR]"""
import os, sys, pickle, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/oect/run/out"
FIG = os.path.join(OUT, "figs"); os.makedirs(FIG, exist_ok=True)
MAIN = "HybridODE-KAN (main)"

def load(stage):
    p = os.path.join(OUT, stage, "preds.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else {}

# ------------------------------------------------------------------ metric functions
def r2(y, yh, w=None):
    w = np.ones_like(y) if w is None else w
    sst = (w * (y - np.average(y, weights=w)) ** 2).sum()
    return 1 - (w * (y - yh) ** 2).sum() / sst if sst > 0 else np.nan

def pointwise(y, yh, w):
    rng = y.max() - y.min()
    return dict(R2=r2(y, yh), R2_timew=r2(y, yh, w), NRMSE_pct=100 * np.sqrt(np.mean((y - yh) ** 2)) / rng if rng > 0 else np.nan,
                MAE_A=np.mean(np.abs(y - yh)), RMSE_A=np.sqrt(np.mean((y - yh) ** 2)))

def segments(vg):
    ch = np.flatnonzero(np.abs(np.diff(vg)) > 1e-9) + 1
    e = np.r_[0, ch, len(vg)]; return list(zip(e[:-1], e[1:]))

def final_value(x, tau, dt, frac=0.1):
    sel = tau >= tau[-1] * (1 - frac)
    return np.average(x[sel], weights=dt[sel])

def decay_time(x, x0, xf, tau, level):
    """time at which (x - xf) has fallen to (1-level) of (x0 - xf)."""
    span = x0 - xf
    if abs(span) < 1e-15: return np.nan
    frac = (x - xf) / span
    idx = np.flatnonzero(frac <= 1 - level)
    return tau[idx[0]] if len(idx) else np.nan

def transient_metrics(r, start_idx=0):
    """Per gate step: peak gate current, transient charge, gate-current decay times, drain settling and t50."""
    out = []
    for a, b in segments(r["vg"]):
        if a < start_idx or b - a < 5: continue
        dt = r["dt"][a:b]; tau = np.cumsum(dt)
        ig, pig, idd, pid = r["ig"][a:b], r["pig"][a:b], r["id"][a:b], r["pid"][a:b]
        igf, pigf = final_value(ig, tau, dt), final_value(pig, tau, dt)
        q, pq = np.sum((ig - igf) * dt), np.sum((pig - pigf) * dt)
        m = dict(peak_ig_err_pct=100 * abs(pig[0] - ig[0]) / abs(ig[0]),
                 charge_err_pct=100 * abs(pq - q) / abs(q) if abs(q) > 0 else np.nan)
        for lev in (0.5, 0.9):
            tm, tp = decay_time(ig, ig[0], igf, tau, lev), decay_time(pig, pig[0], pigf, tau, lev)
            m[f"ig_t{int(lev*100)}_err_dec"] = abs(np.log10(tp / tm)) if (tm > 0 and tp > 0) else np.nan
        idf, pidf = final_value(idd, tau, dt), final_value(pid, tau, dt)
        did = idf - idd[0]
        m["id_settle_err_pct"] = 100 * abs(pidf - idf) / abs(did) if abs(did) > 0.05 * abs(idf) else np.nan
        tm, tp = decay_time(idd, idd[0], idf, tau, 0.5), decay_time(pid, pid[0], pidf, tau, 0.5)
        m["id_t50_err_dec"] = abs(np.log10(tp / tm)) if (abs(did) > 0.05 * abs(idf) and tm > 0 and tp > 0) else np.nan
        out.append(m)
    return pd.DataFrame(out).mean().to_dict() if out else {}

def _mavg(x, n):
    """moving average that uses only available samples at the record edges (no zero-padding bias)"""
    k = np.ones(n); return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")

def lockin(y, t, f=10.0, width_s=0.5):
    dt = np.median(np.diff(t)); n = int(width_s / dt); ph = 2 * np.pi * f * t
    I = _mavg(y * np.cos(ph), n); Q = _mavg(y * np.sin(ph), n)
    return 2 * np.hypot(I, Q), np.arctan2(Q, I)

def lowpass(y, t, width_s=0.5):
    return _mavg(y, int(width_s / np.median(np.diff(t))))

# ------------------------------------------------------------------ per-record tables for step stages
def step_table(store, stage):
    rows = []
    for k, r in store.items():
        _, model, fold, seed, cond, traj = k
        m = r["mask"]; start = int(r.get("score_from", 0))
        row = dict(stage=stage, model=model, fold=fold, seed=seed, condition=cond, traj=traj,
                   params=r.get("params", np.nan), sec_per_epoch=r.get("sec_per_epoch", np.nan))
        for q, (y, yh) in {"id": (r["id"], r["pid"]), "ig": (r["ig"], r["pig"])}.items():
            for mk, v in pointwise(y[m], yh[m], r["dt"][m]).items(): row[f"{mk}_{q}"] = v
        if cond == "normal": row.update(transient_metrics(r, start))
        rows.append(row)
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ D2 pooled metrics
def d2_table(store):
    rows = []; groups = {}
    for k, r in store.items(): groups.setdefault(k[:4], []).append(r)
    for (stage, model, fold, seed), recs in groups.items():
        cat = {q: [] for q in ["id", "pid", "ig", "pig", "dt", "aid", "apid", "aig", "apig", "phg", "pphg", "phd", "pphd", "lid", "lpid"]}
        for r in recs:
            burn = r["burn"]; t = r["t0"]; vg = r["vg"]
            sl = slice(burn, None)
            for q in ["id", "pid", "ig", "pig", "dt"]: cat[q].append(r[q][sl])
            _, phv = lockin(vg - vg.mean(), t)
            for q, qq, ph, pp in [("id", "aid", "phd", None), ("pid", "apid", "pphd", None), ("ig", "aig", "phg", None), ("pig", "apig", "pphg", None)]:
                amp, phase = lockin(r[q] - r[q].mean(), t); cat[qq].append(amp[sl]); cat[ph].append(np.angle(np.exp(1j * (phase - phv)))[sl])
            cat["lid"].append(lowpass(r["id"], t)[sl]); cat["lpid"].append(lowpass(r["pid"], t)[sl])
        c = {q: np.concatenate(v) for q, v in cat.items()}
        row = dict(stage=stage, model=model, seed=seed)
        for q, (y, yh) in {"id": (c["id"], c["pid"]), "ig": (c["ig"], c["pig"])}.items():
            for mk, v in pointwise(y, yh, c["dt"]).items(): row[f"{mk}_{q}"] = v
        row["R2_id_10Hz_amp"] = r2(c["aid"], c["apid"]); row["R2_ig_10Hz_amp"] = r2(c["aig"], c["apig"])
        row["ig_phase_err_deg"] = np.degrees(np.median(np.abs(np.angle(np.exp(1j * (c["pphg"] - c["phg"]))))))
        row["R2_id_lowpass"] = r2(c["lid"], c["lpid"])
        rows.append(row)
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ statistics
def paired_tests(df, metrics, higher_better):
    rows = []
    for met in metrics:
        piv = df.groupby(["model", "traj"])[met].mean().unstack(0)
        if MAIN not in piv: continue
        for other in piv.columns:
            if other == MAIN: continue
            d = (piv[MAIN] - piv[other]).dropna().values
            if not higher_better[met]: d = -d                      # positive = main better
            n = len(d)
            if n < 3 or np.allclose(d, 0): continue
            ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
            try: pw = stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue
            except Exception: pw = np.nan
            k = int((d > 0).sum())
            rows.append(dict(metric=met, vs=other, n=n, mean_improvement=d.mean(), ci_low=ci[0], ci_high=ci[1],
                             p_t=stats.ttest_1samp(d, 0).pvalue, p_wilcoxon=pw, p_sign=stats.binomtest(k, n, 0.5).pvalue, main_better=f"{k}/{n}"))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ run
report = ["# OECT modelling results\n", f"Output folder: `{OUT}`. All p-values two-sided. Metrics computed on log-spaced interval grids (bin-averaged currents).\n"]
fmt = lambda x: f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)

D1M = ["R2_id", "R2_ig", "R2_timew_id", "NRMSE_pct_id", "NRMSE_pct_ig", "MAE_A_id", "MAE_A_ig", "peak_ig_err_pct", "charge_err_pct",
       "ig_t50_err_dec", "ig_t90_err_dec", "id_settle_err_pct", "id_t50_err_dec"]
HB = {m: m.startswith("R2") for m in D1M}

d1 = load("d1")
for _d in sorted(glob.glob(os.path.join(OUT, "d1x*"))): d1.update(load(os.path.basename(_d)))
if d1:
    t1 = step_table(d1, "d1"); t1.to_csv(os.path.join(OUT, "d1_metrics_per_traj.csv"), index=False)
    t1["heldout_absvd"] = t1.traj.str.split("Vd").str[1].astype(float).abs()
    norm = t1[t1.condition == "normal"]
    inner = norm[norm.heldout_absvd < 0.1]; outer = norm[norm.heldout_absvd > 0.1]
    summ = inner.groupby("model")[D1M].mean().join(norm.groupby("model")[["params", "sec_per_epoch"]].first()).sort_values("R2_id", ascending=False)
    summ.to_csv(os.path.join(OUT, "d1_summary_inner.csv"))
    sd = inner.groupby("model")[["R2_id", "R2_ig"]].std().rename(columns=lambda c: c + "_sd")
    byv = norm.pivot_table(index="model", columns="heldout_absvd", values=["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig"], aggfunc="median")
    byv.columns = [f"{a} |Vd|={b}" for a, b in byv.columns]; byv.to_csv(os.path.join(OUT, "d1_by_heldout_vd_median.csv"))
    osum = outer.groupby("model")[["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "charge_err_pct", "ig_t50_err_dec"]].median().sort_values("NRMSE_pct_id")
    report += ["\n## D1 leave-one-|V_d|-out\n",
               f"Seeds: {sorted(int(x) for x in norm.seed.unique())}. Three folds; each holds out both polarities of one |V_d|.",
               "The |V_d| = 0.4 V fold is extrapolation: training then covers only |V_d| ≤ 0.05 V. It is reported separately, because it dominates any mean.\n",
               "### Within-range folds (held-out |V_d| = 0.01 and 0.05 V; 4 trajectories × seeds), means. Rows sorted by R² of I_d\n",
               "Metric meanings:",
               "- R2 / R2_timew: coefficient of determination, unweighted on the log grid (emphasises transients) or weighted by interval duration (emphasises steady state).",
               "- NRMSE_pct: RMSE as % of the measured range of that trajectory. MAE_A: mean absolute error in amperes.",
               "- peak_ig_err_pct: error of the first gate-current interval after each step (% of measured).",
               "- charge_err_pct: error of the transient charge ∫(I_g − I_g,final)dt per step (%).",
               "- ig_t50/t90_err_dec: error of the time for the gate current to complete 50/90% of its decay, in decades (|log10 ratio|).",
               "- id_settle_err_pct: error of the settled drain current, % of the measured drain-current change. id_t50_err_dec: drain-current half-change time error (decades). Both only where the change exceeds 5% of the final value.\n",
               summ.join(sd).to_markdown(floatfmt=".4g"), "",
               "\n### Extrapolation fold (held-out |V_d| = 0.4 V; 2 trajectories × seeds), medians. Sorted by NRMSE of I_d\n",
               osum.to_markdown(floatfmt=".4g"), "",
               "\n### Median R² and NRMSE by held-out |V_d|\n", byv.to_markdown(floatfmt=".3g"), ""]
    mets = [m for m in D1M if m != "R2_timew_id"]
    pt_in = paired_tests(inner, mets, HB); pt_in.to_csv(os.path.join(OUT, "d1_paired_tests_inner.csv"), index=False)
    pt_all = paired_tests(norm, mets, HB); pt_all.to_csv(os.path.join(OUT, "d1_paired_tests_all6.csv"), index=False)
    keym = ["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "charge_err_pct", "ig_t50_err_dec"]
    report += ["\n### Paired tests, main model vs each other model (positive improvement = main better; trajectory level, seed-averaged)\n",
               "Within-range folds only: n = 4 trajectories, so the smallest possible two-sided sign-test or Wilcoxon p is 0.125. These tests cannot reach 0.05; read the effect sizes and win counts.\n",
               pt_in[pt_in.metric.isin(keym)].to_markdown(index=False, floatfmt=".3g"), "",
               "\nAll six trajectories (includes the extrapolation fold; rank-based p-values are the meaningful ones here):\n",
               pt_all[pt_all.metric.isin(keym)][["metric", "vs", "n", "p_wilcoxon", "p_sign", "main_better"]].to_markdown(index=False, floatfmt=".3g"), ""]
    ctrl = t1[t1.model == MAIN].groupby("condition")[["R2_id", "R2_ig"]].agg(["mean", "std"])
    report += ["\n### Temporal-order controls (main model)\n", ctrl.to_markdown(floatfmt=".4g"), ""]

    # figure: predictions on held-out trajectories (seed 0)
    show = [MAIN, "Bernards-type (B1)", "GRU (B4)", "Latent ODE (B6)"]
    trajs = sorted({k[5] for k in d1})
    fig, ax = plt.subplots(2, len(trajs), figsize=(4 * len(trajs), 6.5))
    for j, tr in enumerate(trajs):
        for nm in show:
            ks = [k for k in d1 if k[1] == nm and k[5] == tr and k[4] == "normal" and k[3] == min(norm.seed)]
            if not ks: continue
            r = d1[ks[0]]; tm = r["t0"] + r["dt"] / 2
            if nm == show[0]:
                ax[0, j].plot(tm, r["id"] * 1e3, "k.", ms=2.5, label="measured"); ax[1, j].plot(tm, r["ig"] * 1e3, "k.", ms=2.5)
            ax[0, j].plot(tm, r["pid"] * 1e3, lw=1, label=nm); ax[1, j].plot(tm, r["pig"] * 1e3, lw=1)
        for a in ax[:, j]: a.set_xscale("symlog", linthresh=1e-2); a.set_xlabel("t (s)")
        ax[0, j].set_title(tr)
    ax[0, 0].set_ylabel("I_d (mA)"); ax[1, 0].set_ylabel("I_g (mA)"); ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "d1_predictions.png"), dpi=110); plt.close(fig)

    # figure: error vs time since step (pooled over trajectories, seeds)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for nm in [MAIN, "HybridODE-KAN 4-branch (var.)", "HybridODE-MLP (abl.)", "HybridODE-KAN 1-branch (abl.)", "Bernards-type (B1)", "GRU (B4)", "Latent ODE (B6)"]:
        E = {"id": [], "ig": []}; T = []
        for k, r in d1.items():
            if k[1] != nm or k[4] != "normal": continue
            for a, b in segments(r["vg"]):
                tau = np.cumsum(r["dt"][a:b]); T.append(tau)
                E["id"].append(np.abs(r["pid"][a:b] - r["id"][a:b]) / (np.abs(r["id"]).max()))
                E["ig"].append(np.abs(r["pig"][a:b] - r["ig"][a:b]) / (np.abs(r["ig"]).max()))
        if not T: continue
        T = np.concatenate(T); edges = np.geomspace(4e-4, 5.5, 25); c = 0.5 * (edges[1:] + edges[:-1])
        for i, q in enumerate(["id", "ig"]):
            e = np.concatenate(E[q]); med = [np.median(e[(T >= lo) & (T < hi)]) if ((T >= lo) & (T < hi)).any() else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
            ax[i].loglog(c, med, label=nm)
    for i, q in enumerate(["I_d", "I_g"]): ax[i].set_xlabel("time since gate step (s)"); ax[i].set_ylabel(f"median |error| / max|{q}|"); ax[i].set_title(q)
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "d1_error_vs_time.png"), dpi=110); plt.close(fig)

ext = load("ext")
for _d in sorted(glob.glob(os.path.join(OUT, "ext?*"))): ext.update(load(os.path.basename(_d)))
if ext:
    te = step_table(ext, "ext"); te.to_csv(os.path.join(OUT, "ext_metrics_per_traj.csv"), index=False)
    s = te.groupby("model")[["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "charge_err_pct", "ig_t50_err_dec", "id_settle_err_pct"]].mean().sort_values("R2_id", ascending=False)
    report += ["\n## D1 gate-voltage extrapolation (train on the 0.3 V step, score the 0.5 V step)\n", s.to_markdown(floatfmt=".4g"), ""]

def load_d2_all():
    st = load("d2")
    for _d in sorted(glob.glob(os.path.join(OUT, "d2?*"))):
        tag = os.path.basename(_d)
        for k, v in load(tag).items(): st[(k[0], f"{k[1]} [{tag}]") + k[2:]] = v
    return st
for stage, title in [("d2", "D2 external test (Chalmers; recalibration on cycle 1, test on cycle 2)"), ("s6", "D1b Fig. S6 second device (train V_d ±0.1, ±0.7; test ±0.3, ±1.2)")]:
    st = load_d2_all() if stage == "d2" else load(stage)
    if not st: continue
    if stage == "d2":
        t2 = d2_table(st); t2.to_csv(os.path.join(OUT, "d2_metrics.csv"), index=False)
        cols = ["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "R2_id_lowpass", "R2_id_10Hz_amp", "R2_ig_10Hz_amp", "ig_phase_err_deg"]
        s = t2.groupby("model")[cols].agg(["mean", "std"]); s.columns = [f"{a} {b}" for a, b in s.columns]
        report += [f"\n## {title}\n", "Extra metrics: R2_id_lowpass = drain current after a 0.5 s moving average (the DC sweep); R2_*_10Hz_amp = amplitude of the 10 Hz response from a sliding lock-in (transconductance and gate admittance); ig_phase_err_deg = median absolute error of the gate-current phase relative to V_g.\n",
                   s.sort_values("R2_id mean", ascending=False).to_markdown(floatfmt=".4g"), ""]
        # figure: (a) slow (low-pass) drain current, (b) 10 Hz drain-current amplitude, (c) 10 Hz gate-current amplitude, (d,e) raw zoom
        fig = plt.figure(figsize=(15, 10)); gs_ = fig.add_gridspec(3, 2)
        axA, axB, axC = fig.add_subplot(gs_[0, :]), fig.add_subplot(gs_[1, 0]), fig.add_subplot(gs_[1, 1])
        axD, axE = fig.add_subplot(gs_[2, 0]), fig.add_subplot(gs_[2, 1])
        labs = ["L2 full fine-tune", "L3 from scratch", "GRU (B4)", "Bernards-type (B1)", "L1 physical recalibration"]
        first = True
        for c, lab in zip(["C0", "C1", "C2", "C3", "C4"], labs):
            ks = sorted(k for k in st if k[1] == lab and k[3] == 0)
            if not ks: continue
            T, M, P, MG, PG, AM, AP, AGM, AGP = [], [], [], [], [], [], [], [], []
            for k in ks:
                r = st[k]; bn = r["burn"]; t = r["t0"]
                T.append(t[bn:]); M.append(lowpass(r["id"], t)[bn:]); P.append(lowpass(r["pid"], t)[bn:])
                AM.append(lockin(r["id"] - r["id"].mean(), t)[0][bn:]); AP.append(lockin(r["pid"] - r["pid"].mean(), t)[0][bn:])
                AGM.append(lockin(r["ig"] - r["ig"].mean(), t)[0][bn:]); AGP.append(lockin(r["pig"] - r["pig"].mean(), t)[0][bn:])
                MG.append(r["ig"][bn:]); PG.append(r["pig"][bn:])
            T = np.concatenate(T); cat = lambda x: np.concatenate(x)
            if first:
                axA.plot(T, cat(M) * 1e6, "k", lw=1.5, label="measured"); axB.plot(T, cat(AM) * 1e9, "k", lw=1.5)
                axC.plot(T, cat(AGM) * 1e9, "k", lw=1.5)
                z1 = (T > 259.0) & (T < 259.5); z2 = (T > 331.0) & (T < 331.5)
                axD.plot(T[z1], cat(MG)[z1] * 1e9, "k", lw=1.5); axE.plot(T[z2], cat(MG)[z2] * 1e9, "k", lw=1.5); first = False
            axA.plot(T, cat(P) * 1e6, c, lw=1, label=lab); axB.plot(T, cat(AP) * 1e9, c, lw=1); axC.plot(T, cat(AGP) * 1e9, c, lw=1)
            axD.plot(T[z1], cat(PG)[z1] * 1e9, c, lw=1); axE.plot(T[z2], cat(PG)[z2] * 1e9, c, lw=1)
        axA.set_ylabel("I_d, 0.5 s moving average (µA)"); axA.legend(fontsize=8); axA.set_title("D2 test cycle (seed 0)")
        axB.set_ylabel("10 Hz amplitude of I_d (nA)"); axC.set_ylabel("10 Hz amplitude of I_g (nA)")
        axD.set_ylabel("I_g (nA), on state"); axE.set_ylabel("I_g (nA), off state")
        for a_ in (axB, axC, axD, axE): a_.set_xlabel("t (s)")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "d2_external.png"), dpi=110); plt.close(fig)
    else:
        t6 = step_table(st, "s6"); t6.to_csv(os.path.join(OUT, "s6_metrics_per_traj.csv"), index=False)
        s = t6.groupby("model")[["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "MAE_A_id", "charge_err_pct", "ig_t50_err_dec"]].mean().sort_values("NRMSE_pct_id")
        report += [f"\n## {title}\n", "Channel assignment for this set is inferred (see data card). R² of I_d is not meaningful for the negative-V_d traces whose drain current hardly changes; use NRMSE and MAE.\n", s.to_markdown(floatfmt=".4g"), ""]

open(os.path.join(OUT, "report.md"), "w").write("\n".join(report))
print("\n".join(report))
