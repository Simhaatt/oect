"""Item 7: test of the frozen final model on D1b (Zhang, Rivera-Sierra, Bisquert 2026, Fig. S6: PEDOT:PSS, 0/0.5 V gate pulses,
100 ms half-period, 1.6 s, drain bias +-0.1, +-0.3, +-0.7, +-1.2 V). Protocol fixed in FREEZE.md before this script was run.
Channel rule: the gate channel is the one whose current is the same across drain biases and spikes at the gate edges."""
import os, re, glob, json, pickle, numpy as np, pandas as pd, torch
import oect_lib as L, rev_common as R
NAME = os.environ.get("FINAL", "Compact closed-form sym K3 (C1s)"); TAG = os.environ.get("FTAG", "c1sk3")
OUT = os.path.join(L.OUT_DIR, "d1b"); os.makedirs(OUT, exist_ok=True)
SRC = "/tmp/d1b/Dataset/Figure S6"
def read(f):
    lines = open(f, encoding="utf-8-sig", errors="ignore").read().splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith("DataName")); rows = []
    for l in lines[i0 + 1:]:
        if not l.startswith("DataValue"): break
        rows.append([float(x) for x in l.split(",")[1:4]])
    return np.array(rows)
raw = {}
for f in sorted(glob.glob(os.path.join(SRC, "*.csv"))):
    vd = float(re.search(r"Vd ([+-][0-9.]+)V", f).group(1)); raw[vd] = read(f)
vds = sorted(raw); A = np.stack([raw[v][:, 1] for v in vds]); B = np.stack([raw[v][:, 2] for v in vds]); t = raw[vds[0]][:, 0]
def sameness(X):   # mean pairwise correlation across drain biases
    c = np.corrcoef(X); return float(c[np.triu_indices(len(X), 1)].mean())
def edge_spike(X):  # ratio of the largest |dI| to the median |dI| (spikes at the gate edges)
    d = np.abs(np.diff(X, axis=1)); return float(np.median(d.max(1) / np.median(d, 1)))
info = dict(ch1=dict(sameness=sameness(A), spike=edge_spike(A)), ch2=dict(sameness=sameness(B), spike=edge_spike(B)))
gate_is_1 = info["ch1"]["sameness"] > info["ch2"]["sameness"]
info["gate_channel"] = "MeasResult1" if gate_is_1 else "MeasResult2"; print(info)
IG, ID = (A, B) if gate_is_1 else (B, A)
# gate waveform: edges from the gate-current spikes (mean over drain biases), half-period 100 ms, 0 -> 0.5 V first
g = IG.mean(0); dg = np.diff(g); thr = 0.3 * np.abs(dg).max()
cand = np.flatnonzero(np.abs(dg) > thr) + 1; edges = [cand[0]]
for c in cand[1:]:
    if t[c] - t[edges[-1]] > 0.05: edges.append(c)
edges = np.array(edges); level = np.zeros_like(t)
for j, e in enumerate(edges):
    level[e:] = 0.5 if dg[e - 1] > 0 else 0.0
info["edges_s"] = [float(t[e]) for e in edges]; info["first_edge_up"] = bool(dg[edges[0] - 1] > 0)
seqs = {}
for i, v in enumerate(vds):
    df = pd.DataFrame(dict(t=t, vg=level, vd=np.full_like(t, v), ig=IG[i], id=ID[i]))
    s = L.resample_steps(df, n_bins_per_seg=40); s["vg_init"] = 0.0; seqs[f"D1b_Vd{v:+.1f}"] = s
json.dump(info, open(os.path.join(OUT, "channel_rule.json"), "w"), indent=1)
names = sorted(seqs); small = [n for n in names if abs(float(n.split("Vd")[1])) < 0.35]; big = [n for n in names if n not in small]
store = {}
# (a) train on |V_D| = 0.1, 0.3 V, test on 0.7, 1.2 V
sc = L.Scaler([seqs[n] for n in small], vg_range=(0.0, 0.5)); btr = L.make_batch([seqs[n] for n in small], sc)
bte = L.make_batch([seqs[n] for n in big], sc)
L.set_seed(0); m = L.MODELS[NAME](); L.train(m, btr, L.EPOCHS, lr=1e-2)
R.record(store, ("d1b_a", NAME, 0, 0, "normal"), m, bte, sc, [seqs[n] for n in big], big)
R.record(store, ("d1b_a_train", NAME, 0, 0, "normal"), m, btr, sc, [seqs[n] for n in small], small)
# (b) D1 fit (all six records + transfer shape), only the two current scales refitted on the split-(a) training records
scD = pickle.load(open(os.path.join(L.OUT_DIR, f"interp_{TAG}T", "scaler.pkl"), "rb"))
mD = L.MODELS[NAME](); mD.load_state_dict(torch.load(os.path.join(L.OUT_DIR, f"interp_{TAG}T", "models", "main_all_s0.pt")))
btrD = L.make_batch([seqs[n] for n in small], scD); bteD = L.make_batch([seqs[n] for n in big], scD)
with torch.no_grad():
    o = mD(btrD); msk = btrD["mask"] > 0
    kd = float((o["id"][msk] * btrD["id_n"][msk]).sum() / (o["id"][msk] ** 2).sum()); kg = float((o["ig"][msk] * btrD["ig_n"][msk]).sum() / (o["ig"][msk] ** 2).sum())
class Scaled(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, b): o = s.m(b); return dict(id=o["id"] * kd, ig=o["ig"] * kg)
R.record(store, ("d1b_b", NAME, 0, 0, "normal"), Scaled(mD), bteD, scD, [seqs[n] for n in big], big, dict(k_id=kd, k_ig=kg))
pickle.dump(store, open(os.path.join(OUT, f"preds_{TAG}.pkl"), "wb"))
rows = []
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.py")).read().split("# ------------------------------------------------------------------ run")[0]
import sys; sys.argv = [sys.argv[0], L.OUT_DIR]; G = {}; exec(src, G)
T = G["step_table"](store, "d1b"); T = T[T.condition == "normal"]
T.to_csv(os.path.join(OUT, f"metrics_{TAG}.csv"), index=False)
print(f"scale factors (b): k_id={kd:.3f}, k_ig={kg:.3f}")
res = {}
for key in ("d1b_a", "d1b_b", "d1b_a_train"):
    st = {k: v for k, v in store.items() if k[0] == key}; t_ = G["step_table"](st, key); t_ = t_[t_.condition == "normal"]
    res[key] = t_[["R2_id", "R2_ig", "NRMSE_pct_id", "NRMSE_pct_ig", "charge_err_pct"]].median().to_dict(); res[key]["per_record"] = t_[["traj", "R2_id", "R2_ig", "NRMSE_pct_id", "charge_err_pct"]].round(4).to_dict("records")
json.dump(dict(info=info, results=res, k_id=kd, k_ig=kg), open(os.path.join(OUT, f"summary_{TAG}.json"), "w"), indent=1, default=float)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_record"} for k, v in res.items()}, indent=1, default=float))
