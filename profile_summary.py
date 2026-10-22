"""Profile-likelihood summary table.  python profile_summary.py <tag> [reference summary csv for the 'meaning' column]"""
import sys, json, glob, numpy as np, pandas as pd
tag = sys.argv[1]; OUT = "/home/claude/oect/run/out/ident3/"
mean = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else OUT + "c1sk3sr_profile_summary.csv").set_index("param")["meaning"].to_dict()
R = {}
for f in sorted(glob.glob(OUT + f"{tag}_profiles_*.json")):
    if f.endswith(("_0-0.json", "_1-10.json")): continue          # 0-0: reference check; 1-10: superseded run before a restart (v2)
    R.update(json.load(open(f)))
rows = []
for k, e in R.items():
    lo, hi, v = e["lo"], e["hi"], e["value"]
    rel = ((hi - lo) / 2 / (1.0 if k.startswith(("cm_lw", "cm_c")) else abs(v))) if lo is not None and hi is not None and v != 0 else np.nan   # ln-scale: absolute half-width
    rows.append(dict(param=k, meaning=mean.get(k, ""), value=v, ci_lo=lo, ci_hi=hi, rel=rel, gn_se=e["se_gn"], min_dJ=e["min_dJ"]))
D = pd.DataFrame(rows); D.to_csv(OUT + f"{tag}_profile_summary.csv", index=False); print(D.round(4).to_string(index=False))
