"""Paired record-level comparisons for the new tests (seed-averaged per record)."""
import os, numpy as np, pandas as pd
from scipy import stats
OUT = "/home/claude/oect/run/out"
def paired(df, ref, others, met, lower=True, key=("model", "traj")):
    piv = df.groupby(list(key))[met].mean().unstack(0); rows = []
    for o in others:
        if o not in piv or ref not in piv: continue
        d = (piv[o] - piv[ref]).dropna() * (1 if lower else -1)      # positive = ref better
        n = len(d); wins = int((d > 0).sum())
        w = stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue if n >= 2 and np.any(d != 0) else np.nan
        sg = stats.binomtest(wins, n, 0.5).pvalue
        bs = np.random.default_rng(0).choice(d.values, (10000, n)).mean(1)
        rows.append(dict(metric=met, ref=ref, other=o, n=n, ref_better=wins, mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_wilcoxon=w, p_sign=sg))
    return rows
BH = "Bernards-hybrid KAN 4b (v4)"
E = pd.read_csv(os.path.join(OUT, "extT_metrics_per_traj.csv")); E["mp"] = E.model + " | " + E.protocol
R = []
ref = BH + " | anchor"
oth = [m for m in E.mp.unique() if m != ref]
for met in ["NRMSE_timew_id", "NRMSE_pct_id", "charge_err_pct", "end_level_err_pct", "NRMSE_timew_ig"]:
    R += paired(E.rename(columns={"model": "m0"}).rename(columns={"mp": "model"}), ref, oth, met)
P = pd.read_csv(os.path.join(OUT, "p3_metrics_per_traj.csv")); P = P[P.split == "test"]
for pr in ["p3rate", "p3vd"]:
    Q = P[P.protocol == pr]
    for met, low in [("NRMSE_id", True), ("NRMSE_ig", True)]:
        for r in paired(Q, BH, [m for m in Q.model.unique() if m != BH], met, low): r["metric"] = pr + ":" + met; R.append(r)
S = pd.DataFrame(R); S.to_csv(os.path.join(OUT, "stats_new.csv"), index=False)
pd.set_option("display.width", 220); print(S.round(3).to_string())
