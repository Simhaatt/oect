"""Table-III metrics for any set of stages.  Used by the 2026-10 revision experiments (K ablation, C1t, multi-start, ...).
d1_summary(stage_noT, stage_T)  -> within-range means and 0.4 V medians per model
ext_summary(stage_noT, stage_T) -> gate-step medians per model"""
import os, sys, pickle, numpy as np, pandas as pd
OUT = os.environ.get("OUTA", "/home/claude/oect/run/out")
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.py")).read().split("# ------------------------------------------------------------------ run")[0]
_argv = sys.argv; sys.argv = [sys.argv[0], OUT]; G = {}; exec(_src, G); sys.argv = _argv

def load(stages):
    st = {}
    for s in ([stages] if isinstance(stages, str) else stages):
        p = os.path.join(OUT, s, "preds.pkl")
        if os.path.exists(p): st.update(pickle.load(open(p, "rb")))
    return st

def extra_metrics(st):
    rows = []
    for k, v in st.items():
        t = v["t0"]; hi = t >= 9.0; rng = v["id"].max() - v["id"].min()
        sc = t >= 5.0; tau = t[sc] - 5.0; w = v["dt"][sc]; e = (v["pid"] - v["id"])[sc]
        nr = lambda mm: 100 * np.sqrt(np.sum(w[mm] * e[mm] ** 2) / np.sum(w[mm])) / rng
        rows.append(dict(model=k[1], seed=k[3], traj=k[-1], NRMSE_timew_id=nr(tau >= 0),
                         NRMSE_early_id=100 * np.sqrt(np.mean(e[tau < 0.05] ** 2)) / rng,
                         end_level_err_pct=100 * abs(v["pid"][hi].mean() - v["id"][hi].mean()) / rng))
    return pd.DataFrame(rows)

def d1_table(stage):
    T = G["step_table"](load(stage), "x"); T = T[T.condition == "normal"]
    T["absvd"] = T.traj.str.split("Vd").str[1].astype(float).abs(); return T

def d1_summary(stage_noT, stage_T=None):
    out = {}
    for tag, stg in (("", stage_noT), ("+T", stage_T)):
        if stg is None: continue
        T = d1_table(stg); inn, ext = T[T.absvd < .1], T[T.absvd > .1]
        for m, g in inn.groupby("model"):
            r = out.setdefault(m, {})
            r["R2_Id" + tag] = g.R2_id.mean(); r["R2_Ig" + tag] = g.R2_ig.mean(); r["charge%" + tag] = g.charge_err_pct.mean()
            r["params"] = g.params.iloc[0]
        for m, g in ext.groupby("model"): out.setdefault(m, {})["NRMSE0.4" + tag] = g.NRMSE_pct_id.median()
    return pd.DataFrame(out).T

def ext_summary(stage_noT, stage_T=None):
    out = {}
    for tag, stg in (("", stage_noT), ("+T", stage_T)):
        if stg is None: continue
        st = load(stg); T = G["step_table"](st, "x").merge(extra_metrics(st), on=["model", "seed", "traj"])
        for m, g in T.groupby("model"):
            r = out.setdefault(m, {})
            r["step_tw" + tag] = g.NRMSE_timew_id.median(); r["step_early" + tag] = g.NRMSE_early_id.median()
            r["step_end" + tag] = g.end_level_err_pct.median(); r["step_charge" + tag] = g.charge_err_pct.median()
    return pd.DataFrame(out).T

# ---------------- D2, D3, D4 summaries for arbitrary stages
def d2_summary(stage):
    t = G["d2_table"](load(stage)); return t.groupby("model")[["R2_id", "R2_ig", "R2_id_10Hz_amp", "R2_ig_10Hz_amp", "ig_phase_err_deg"]].mean()

def _r2(y, yh):
    s = ((y - y.mean()) ** 2).sum(); return 1 - ((y - yh) ** 2).sum() / s if s > 0 else np.nan

def d3_table(stage):
    st = load(stage); rows = []
    for k, v in st.items():
        if k[0].endswith("_train"): continue
        m = v["mask"]; rows.append(dict(model=k[1], group=k[2], traj=k[-1], R2_id=_r2(v["id"][m], v["pid"][m]), R2_ig=_r2(v["ig"][m], v["pig"][m])))
    return pd.DataFrame(rows)

def d3_summary(stage): return d3_table(stage).groupby("model")[["R2_id", "R2_ig"]].median()

def _mav(x, k): ker = np.ones(k) / k; return np.convolve(x, ker, "same") / np.convolve(np.ones_like(x), ker, "same")
def _dc_amp(x, k): dc = _mav(x, k); return dc, np.sqrt(2 * _mav((x - dc) ** 2, 5 * k))

def d4_table(stage):
    st = load(stage); groups = {}
    for k, v in st.items(): groups.setdefault(k[1:4], []).append(v)
    rows = []
    for (model, dev, seed), recs in groups.items():
        c = {q: [] for q in ["id_dc", "pid_dc", "ig_dc", "pig_dc", "id_a", "pid_a", "ig_a", "pig_a"]}
        for r in recs:
            k = int(round(0.1 / np.median(r["dt"]))); b = r["burn"]
            for q in ["id", "ig"]:
                d0, a0 = _dc_amp(r[q], k); d1, a1 = _dc_amp(r["p" + q], k)
                c[q + "_dc"].append(d0[b:]); c["p" + q + "_dc"].append(d1[b:]); c[q + "_a"].append(a0[b:]); c["p" + q + "_a"].append(a1[b:])
        c = {q: np.concatenate(v) for q, v in c.items()}
        rows.append(dict(model=model.split(" | ")[0], device=dev, seed=seed, R2_id_slow=_r2(c["id_dc"], c["pid_dc"]), R2_ig_slow=_r2(c["ig_dc"], c["pig_dc"]),
                         R2_id_10Hz=_r2(c["id_a"], c["pid_a"]), R2_ig_10Hz=_r2(c["ig_a"], c["pig_a"])))
    return pd.DataFrame(rows)

def d4_summary(stage):
    D = d4_table(stage); S = D.groupby("model")[["R2_id_slow", "R2_id_10Hz", "R2_ig_10Hz"]].median()
    S["both_10Hz>0.9"] = D.groupby("model").apply(lambda g: int(((g.R2_id_10Hz > 0.9) & (g.R2_ig_10Hz > 0.9)).sum()))
    return S
