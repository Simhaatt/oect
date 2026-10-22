"""D3 (P3HT) sweep tests. python p3_analysis.py"""
import os, pickle, glob, numpy as np, pandas as pd
OUT = os.environ.get("OUTA", "/home/claude/oect/run/out")
def r2(y, yh): s = ((y - y.mean()) ** 2).sum(); return 1 - ((y - yh) ** 2).sum() / s if s > 0 else np.nan
def loop_area(vg, i):  # signed area of the I-V loop over the record (shoelace), per sweep cycle
    return 0.5 * np.sum(vg[:-1] * i[1:] - vg[1:] * i[:-1])
rows = []
for stage in ["p3rate", "p3vd"]:
    p = os.path.join(OUT, stage, "preds.pkl")
    if not os.path.exists(p): continue
    st = pickle.load(open(p, "rb"))
    for k, v in st.items():
        split = "train" if k[0].endswith("_train") else "test"
        m = v["mask"]; y, yh, g, gh = v["id"][m], v["pid"][m], v["ig"][m], v["pig"][m]; vg = v["vg"][m]
        rng = lambda a: a.max() - a.min()
        A, Ah = loop_area(vg, y), loop_area(vg, yh); B, Bh = loop_area(vg, g), loop_area(vg, gh)
        rows.append(dict(protocol=stage, split=split, model=k[1], group=k[2], seed=k[3], traj=k[-1],
                         R2_id=r2(y, yh), R2_ig=r2(g, gh), NRMSE_id=100 * np.sqrt(np.mean((y - yh) ** 2)) / rng(y),
                         NRMSE_ig=100 * np.sqrt(np.mean((g - gh) ** 2)) / rng(g),
                         loop_id_err_pct=100 * abs(Ah - A) / abs(A), loop_ig_err_pct=100 * abs(Bh - B) / abs(B)))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "p3_metrics_per_traj.csv"), index=False)
pd.set_option("display.width", 220)
for (pr, sp), g in D.groupby(["protocol", "split"]):
    print(f"\n== {pr} {sp}: medians over records x seeds")
    print(g.groupby("model")[["R2_id", "R2_ig", "NRMSE_id", "NRMSE_ig", "loop_id_err_pct", "loop_ig_err_pct"]].median().round(3).sort_values("NRMSE_id").to_string())
