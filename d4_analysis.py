"""D4 (three more polymers, Chalmers): slow-current and 10 Hz-amplitude R^2 on the return sweep."""
import os, pickle, glob, numpy as np, pandas as pd
OUT = os.environ.get("OUTA", "/home/claude/oect/run/out")
def mav(x, k): ker = np.ones(k) / k; return np.convolve(x, ker, "same") / np.convolve(np.ones_like(x), ker, "same")
def dc_amp(x, k): dc = mav(x, k); return dc, np.sqrt(2 * mav((x - dc) ** 2, 5 * k))   # amplitude: 0.5 s window
def r2(y, yh): return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
st = {}
for p in glob.glob(os.path.join(OUT, "d4*", "preds.pkl")): st.update(pickle.load(open(p, "rb")))
groups = {}
for k, v in st.items(): groups.setdefault(k[1:4], []).append(v)
rows = []
for (model, dev, seed), recs in groups.items():
    c = {q: [] for q in ["id_dc", "pid_dc", "ig_dc", "pig_dc", "id_a", "pid_a", "ig_a", "pig_a"]}
    for r in recs:
        k = int(round(0.1 / np.median(r["dt"]))); b = r["burn"]
        for q in ["id", "ig"]:
            d0, a0 = dc_amp(r[q], k); d1, a1 = dc_amp(r["p" + q], k)
            c[q + "_dc"].append(d0[b:]); c["p" + q + "_dc"].append(d1[b:]); c[q + "_a"].append(a0[b:]); c["p" + q + "_a"].append(a1[b:])
    c = {q: np.concatenate(v) for q, v in c.items()}
    rows.append(dict(model=model.split(" | ")[0], job=model.split(" | ")[1], device=dev, seed=seed,
                     R2_id_slow=r2(c["id_dc"], c["pid_dc"]), R2_ig_slow=r2(c["ig_dc"], c["pig_dc"]),
                     R2_id_10Hz=r2(c["id_a"], c["pid_a"]), R2_ig_10Hz=r2(c["ig_a"], c["pig_a"])))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "d4_metrics.csv"), index=False)
pd.set_option("display.width", 220)
M = D.groupby(["device", "model", "job"])[["R2_id_slow", "R2_ig_slow", "R2_id_10Hz", "R2_ig_10Hz"]].mean().round(3)
M["n"] = D.groupby(["device", "model", "job"]).size(); print(M.to_string())
