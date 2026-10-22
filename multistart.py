"""Item 5: 10 starts of a compact model on every D1 fold (drain-bias folds, no transfer constraint) and on the gate-step split.
python multistart.py "<model name>" <tag>   -> out/ms_<tag>/preds.pkl (model label carries the start index)"""
import os, sys, pickle, time, numpy as np, torch
import oect_lib as L, rev_common as R
name, tag = sys.argv[1], sys.argv[2]; NST = int(os.environ.get("NSTART", "10"))
OD = os.path.join(L.OUT_DIR, f"ms_{tag}"); os.makedirs(OD, exist_ok=True); P = os.path.join(OD, "preds.pkl")
store = pickle.load(open(P, "rb")) if os.path.exists(P) else {}
def save(): pickle.dump(store, open(P + ".tmp", "wb")); os.replace(P + ".tmp", P)
for st in range(NST):
    lab = f"{name} | start {st}"
    for fold in L.splits["D1_leave_one_absvd_out"]:
        key = ("d1", lab, fold["fold"], 0, "normal")
        if any(k[:5] == key for k in store): continue
        tr, te = fold["train"], fold["test"]; sc = L.Scaler([L.SEQ[t] for t in tr], vg_range=L.D1_VG_RANGE)
        btr = L.make_batch([L.SEQ[t] for t in tr], sc); seqs = [L.SEQ[t] for t in te]; bte = L.make_batch(seqs, sc)
        L.set_seed(0); m = R.random_init(L.MODELS[name](), st); info = L.train(m, btr, L.EPOCHS, lr=1e-2)
        R.record(store, key, m, bte, sc, seqs, te, dict(params=R.n_free(m), final_loss=info["hist"][-1][0])); save()
        print(time.strftime("%H:%M:%S"), lab, "fold", fold["fold"], f"loss {info['hist'][-1][0]:.4f}", flush=True)
    key = ("ext", lab, 0, 0, "normal")
    if not any(k[:5] == key for k in store):
        def window_seq(s, lo, hi):
            mm = (s["t0"] >= lo - 1e-9) & (s["t0"] < hi - 1e-9); return {k: (v[mm] if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        trn = [window_seq(L.SEQ[t], 0, 5) for t in L.D1_IDS]; sc = L.Scaler(trn, vg_range=L.D1_VG_RANGE)
        full = [L.SEQ[t] for t in L.D1_IDS]; btr = L.make_batch(trn, sc); nf = len(trn[0]["dt"]); bte = L.make_batch(full, sc, mask_from=nf)
        L.set_seed(0); m = R.random_init(L.MODELS[name](), st); info = L.train(m, btr, L.EPOCHS, lr=1e-2)
        R.record(store, key, m, bte, sc, full, L.D1_IDS, dict(score_from=nf, final_loss=info["hist"][-1][0])); save()
        print(time.strftime("%H:%M:%S"), lab, "gate step", flush=True)
print("finished")
