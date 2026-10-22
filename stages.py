"""Training stages. Usage: python stages.py d1|ext|interp|d2|s6
Each stage saves predictions (pickle) and model weights under OUT_DIR/<stage>/ and can resume."""
import os, sys, pickle, time
import numpy as np, torch
import oect_lib as L

EPOCHS, EPOCHS_D2, SEEDS = L.EPOCHS, int(os.environ.get("EPOCHS_D2", 200 if not L.QUICK else 10)), L.SEEDS
stage = sys.argv[1]
MAINM = os.environ.get("MAIN_MODEL", L.MAIN)          # model used for interp / transfer stages
kind = "d4" if stage.startswith("d4") else "p3" if stage.startswith("p3") else "interp" if stage.startswith("interp") else ("d2" if stage.startswith("d2") else ("s6" if stage.startswith("s6") else
        ("d1" if stage.startswith("d1") else ("ext" if stage.startswith("ext") else stage))))
OD = os.path.join(L.OUT_DIR, stage); os.makedirs(os.path.join(OD, "models"), exist_ok=True)
PRED = os.path.join(OD, "preds.pkl")
store = pickle.load(open(PRED, "rb")) if os.path.exists(PRED) else {}
def save(): pickle.dump(store, open(PRED + ".tmp", "wb")); os.replace(PRED + ".tmp", PRED)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def lr_for(name): return 1e-2 if name.startswith(("Bernards", "Bisquert", "Diffusion", "Compact")) else 3e-3

def record(key, m, b, sc, seqs, names, extra=None):
    pid, pig = L.predict(m, b, sc)
    for i, (s, nm) in enumerate(zip(seqs, names)):
        n = len(s["dt"]); msk = b["mask"][i].cpu().numpy()[:n] > 0
        store[key + (nm,)] = dict(t0=s["t0"], dt=s["dt"], vg=s["vg"], vd=s["vd"], id=s["id"], ig=s["ig"],
                                  pid=pid[i][:n], pig=pig[i][:n], mask=msk, **(extra or {}))

def done(prefix): return any(k[:len(prefix)] == prefix for k in store)

if kind == "d1":
    folds = L.splits["D1_leave_one_absvd_out"]; rng = np.random.default_rng(0)
    only = os.environ.get("ONLY", "").split(",") if stage != "d1" else None
    for seed in SEEDS:
        for fold in folds:
            tr, te = fold["train"], fold["test"]
            sc = L.Scaler([L.SEQ[t] for t in tr], vg_range=L.D1_VG_RANGE)
            btr = L.make_batch([L.SEQ[t] for t in tr], sc); seqs = [L.SEQ[t] for t in te]; bte = L.make_batch(seqs, sc)
            for name, fn in L.MODELS.items():
                if only is not None and name not in only: continue
                if only is None and "(var.)" in name: continue
                key = ("d1", name, fold["fold"], seed, "normal")
                if done(key): continue
                L.set_seed(seed); m = fn(); lam = 0.0 if "no-Ig" in name else L.LAMBDA_IG
                if stage.startswith("d1T"):    # transfer-curve anchor, only curves at drain biases in the training fold
                    vds = sorted({round(float(L.SEQ[t]["vd"].mean()), 2) for t in tr})
                    tb = L.make_transfer_batch(L.transfer_targets(vd_keep=vds), sc, hold_T=1 if hasattr(m, "s_eq") else 60)
                    info = L.train(m, btr, EPOCHS, lr=lr_for(name), lam_ig=lam, tb=tb, tr_w=L.TR_WEIGHT)
                else:
                    info = L.train(m, btr, EPOCHS, lr=lr_for(name), lam_ig=lam)
                record(key, m, bte, sc, seqs, te, dict(params=L.nparams(m), sec_per_epoch=info["sec_per_epoch"],
                                                       final_loss=info["hist"][-1][0] if info["hist"] else np.nan))
                torch.save(m.state_dict(), os.path.join(OD, "models", f"{name}_f{fold['fold']}_s{seed}.pt".replace(" ", "_").replace("/", "-")))
                if name == L.MAIN and not stage.startswith("d1T"):   # temporal-order controls
                    for how in ["shuffled", "reversed"]:
                        ps = []
                        for s in seqs:
                            idx = np.arange(len(s["dt"])); idx = rng.permutation(idx) if how == "shuffled" else idx[::-1]
                            ps.append({k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in s.items()})
                        record(("d1", name, fold["fold"], seed, how), m, L.make_batch(ps, sc), sc, ps, te)
                save(); log(stage, name, "fold", fold["fold"], "seed", seed, f"{info['sec_per_epoch']:.3f}s/ep")

elif kind == "ext":
    def window_seq(s, lo, hi):
        mm = (s["t0"] >= lo - 1e-9) & (s["t0"] < hi - 1e-9); return {k: (v[mm] if isinstance(v, np.ndarray) else v) for k, v in s.items()}
    names = [L.MAIN, "HybridODE-MLP (abl.)", "Bernards-type (B1)", "Bisquert-type (B2)", "GRU (B4)", "Bounded KAN-GRU (B5)", "Latent ODE (B6)"]
    if os.environ.get("EXT_NAMES"): names = os.environ["EXT_NAMES"].split(",")
    for seed in SEEDS:
        tr = [window_seq(L.SEQ[t], 0, 5) for t in L.D1_IDS]; sc = L.Scaler(tr, vg_range=L.D1_VG_RANGE)
        full = [L.SEQ[t] for t in L.D1_IDS]; btr = L.make_batch(tr, sc); nfirst = len(tr[0]["dt"])
        bte = L.make_batch(full, sc, mask_from=nfirst)
        for name in names:
            key = ("ext", name, 0, seed, "normal")
            if done(key): continue
            L.set_seed(seed); m = L.MODELS[name]()
            if stage.startswith("extT"):     # static transfer-curve anchor (Fig S6 curves, 0-0.6 V)
                tb = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1 if hasattr(m, "s_eq") else 60)
                info = L.train(m, btr, EPOCHS, lr=lr_for(name), tb=tb, tr_w=L.TR_WEIGHT)
                with torch.no_grad(): trp = (L.transfer_pred(m, tb).cpu().numpy() * sc.id_s)
                extra = dict(score_from=nfirst, transfer_pred=trp)
            else:
                info = L.train(m, btr, EPOCHS, lr=lr_for(name)); extra = dict(score_from=nfirst)
            record(key, m, bte, sc, full, L.D1_IDS, extra); save(); log(stage, name, seed, f"{info['sec_per_epoch']:.3f}s/ep")
            torch.save(m.state_dict(), os.path.join(OD, "models", f"{name}_s{seed}.pt".replace(" ", "_").replace("/", "-")))

elif kind == "interp":
    mname = {"interp": L.MAIN, "interp4": "HybridODE-KAN 4-branch (var.)"}.get(stage, MAINM)
    for seed in SEEDS:
        p = os.path.join(OD, "models", f"main_all_s{seed}.pt")
        if os.path.exists(p): continue
        sc = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE); b = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc)
        L.set_seed(seed); m = L.MODELS[mname]()
        if stage.endswith("T"):
            tb = L.make_transfer_batch(L.transfer_targets(), sc, hold_T=1); L.train(m, b, EPOCHS, lr=lr_for(mname), tb=tb, tr_w=L.TR_WEIGHT)
        else: L.train(m, b, EPOCHS, lr=lr_for(mname))
        torch.save(m.state_dict(), p); pickle.dump(sc, open(os.path.join(OD, "scaler.pkl"), "wb")); log(stage, seed)

elif kind == "d4":
    # D4: one triangular cycle per device; adaptation on the first (down or up) sweep (0-100 s), test on the return sweep.
    sc1 = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE)
    names = os.environ.get("D4_DEV", "Fig.S08,Fig.S09,Fig.S12,Fig.S13").split(",")
    jobs = os.environ.get("JOBS", "L2,L3,C1,B7,GRU").split(",")
    pre = {"HybridODE-KAN 4b Veff (v3)": "interpv3", "Bernards-hybrid KAN 4b (v4)": "interpBHT"}
    E4 = int(os.environ.get("EPOCHS_D4", "150"))
    for dev in names:
        seq = L.d4_seq(dev); qd = L.D4_INFO[dev][2]
        def windows(lo, hi, win_s=2.0, burn_s=0.5):
            out, t = [], lo
            while t + win_s <= hi + 1e-9:
                mm = (seq["t0"] >= t) & (seq["t0"] < t + win_s); w = {kk: vv[mm] for kk, vv in seq.items()}; w["vg_init"] = float(w["vg"][0]); out.append(w); t += win_s
            return out, int(round(burn_s / np.median(seq["dt"])))
        cal, burn = windows(0, 100); test, _ = windows(100, 200)
        sc = L.Scaler(cal); bcal = L.make_batch(cal, sc, mask_from=burn, per_seq_weight=False); bcal["acamp_n"] = int(round(0.1 / np.median(seq["dt"])))
        bte = L.make_batch(test, sc, mask_from=burn, per_seq_weight=False); tnames = [f"{dev}_w{i:03d}" for i in range(len(test))]
        for seed in SEEDS:
            for job in jobs:
                cands = {"L2": [m for m in pre], "L3": [m for m in pre], "C1": ["Compact closed-form 4b Veff (C1)"], "C2": ["Compact Bernards 4b (C2)"], "C1s": ["Compact closed-form sym (C1s)"], "C1r": ["Compact closed-form reduced (C1r)"], "C2s": ["Compact Bernards sym (C2s)"], "B7": ["Diffusion-type (B7)"], "GRU": ["GRU (B4)"]}.get(job, [job[2:]] if job.startswith("M=") else None)
                for mname in cands:
                    if seed > 0 and (job in ("C1", "C2", "C1s", "C1r", "C2s", "B7") or mname.startswith("Compact")): continue
                    key = ("d4", f"{mname} | {job}", dev, seed, "normal")
                    if done(key): continue
                    L.set_seed(seed); m = L.MODELS[mname]()
                    if getattr(m, "kind", "").startswith("bh"): m.qdir = qd
                    if job == "L2":
                        m.load_state_dict(torch.load(os.path.join(L.OUT_DIR, pre[mname], "models", f"main_all_s{seed}.pt")), strict=False)
                        if getattr(m, "kind", "").startswith("bh"): m.qdir = qd
                    info = L.train(m, bcal, E4, lr=lr_for(mname))
                    record(key, m, bte, sc, test, tnames, dict(burn=burn, device=dev)); save(); log(stage, dev, mname, job, seed, f"{info['sec_per_epoch']:.2f}s/ep")
                    torch.save(m.state_dict(), os.path.join(OD, "models", f"{dev}_{job}_{mname}_s{seed}.pt".replace(" ", "_").replace("/", "-"))); pickle.dump(sc, open(os.path.join(OD, "models", f"{dev}_scaler.pkl"), "wb"))

elif kind == "p3":
    # D3 (P3HT, Technion): p3rate = train on 17 and 34 mV/s sweeps, test on 68 and 135 mV/s (groups C, D);
    # p3vd = train on |V_d| = 0.05, 0.10 V, test on 0.15, 0.20 V (groups A, B). One model per group.
    names = os.environ.get("P3_NAMES", "Bernards-hybrid KAN 4b (v4),HybridODE-KAN 4b Veff (v3),HybridODE-KAN 4-branch (var.),HybridODE-MLP 4b Veff (v3),Compact closed-form 4b Veff (C1),Compact Bernards 4b (C2),Diffusion-type (B7),Bernards-type (B1),GRU (B4),Compact Bernards 4b no-DL (C2n)").split(",")
    det = ("Compact", "Diffusion", "Bernards-type")
    if "rate" in stage: groups = {g: ([k for k in L.P3 if k.startswith(f"D3{g}") and k.endswith(("_r17", "_r34"))],
                                      [k for k in L.P3 if k.startswith(f"D3{g}") and not k.endswith(("_r17", "_r34"))]) for g in "CD"}
    else: groups = {g: ([k for k in L.P3 if k.startswith(f"D3{g}") and ("0.05" in k or "0.10" in k)],
                        [k for k in L.P3 if k.startswith(f"D3{g}") and ("0.15" in k or "0.20" in k)]) for g in "AB"}
    for seed in SEEDS:
        for g, (tr, te) in groups.items():
            sc = L.Scaler([L.P3[t] for t in tr]); btr = L.make_batch([L.P3[t] for t in tr], sc)
            seqs = [L.P3[t] for t in te]; bte = L.make_batch(seqs, sc)
            for name in names:
                if seed > 0 and name.startswith(det): continue        # deterministic models: one seed
                key = (stage, name, g, seed, "normal")
                if done(key): continue
                L.set_seed(seed); m = L.MODELS[name]()
                if hasattr(m, "kind") and m.kind.startswith("bh"): m.qdir = -1.0     # accumulation mode
                info = L.train(m, btr, EPOCHS, lr=lr_for(name))
                record(key, m, bte, sc, seqs, te, dict(params=L.nparams(m), sec_per_epoch=info["sec_per_epoch"]))
                record((stage + "_train", name, g, seed, "normal"), m, btr, sc, [L.P3[t] for t in tr], tr)
                torch.save(m.state_dict(), os.path.join(OD, "models", f"{name}_{g}_s{seed}.pt".replace(" ", "_").replace("/", "-"))); pickle.dump(sc, open(os.path.join(OD, "models", f"{g}_scaler.pkl"), "wb"))
                save(); log(stage, name, g, seed, f"{info['sec_per_epoch']:.3f}s/ep")

elif kind in ("d2", "s6"):
    sc1 = L.Scaler([L.SEQ[t] for t in L.D1_IDS], vg_range=L.D1_VG_RANGE); b_all = L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc1)
    if kind == "d2":
        d2 = L.resample_uniform(L.get_traj("D2_sweep"), 0.002)
        def windows(seq, lo, hi, win_s=2.0, burn_s=0.5):
            out, t = [], lo
            while t + win_s <= hi + 1e-9:
                mm = (seq["t0"] >= t) & (seq["t0"] < t + win_s); w = {k: v[mm] for k, v in seq.items()}; w["vg_init"] = float(w["vg"][0]); out.append(w); t += win_s
            return out, int(round(burn_s / np.median(seq["dt"])))
        cal, burn = windows(d2, 0, 200); test, _ = windows(d2, 200, 400)
        sc = L.Scaler(cal); bcal = L.make_batch(cal, sc, mask_from=burn, per_seq_weight=False)
        bte = L.make_batch(test, sc, mask_from=burn, per_seq_weight=False); tnames = [f"D2_w{i:03d}" for i in range(len(test))]
        extra = dict(burn=burn)
        if L.AC_WEIGHT > 0: bcal["ac_n"] = int(round(0.1 / np.median(d2["dt"])))   # one 10 Hz period
    else:
        s6 = sorted(t for t in L.SEQ if t.startswith("D1bS6"))
        trn = [t for t in s6 if t.endswith(("+0.1", "-0.1", "+0.7", "-0.7"))]; tnames = [t for t in s6 if t not in trn]
        sc = L.Scaler([L.SEQ[t] for t in trn]); bcal = L.make_batch([L.SEQ[t] for t in trn], sc)
        test = [L.SEQ[t] for t in tnames]; bte = L.make_batch(test, sc); extra = {}
    for seed in SEEDS:
        base_p = os.path.join(L.OUT_DIR, os.environ.get("INTERP_SUB", "interp"), "models", f"main_all_s{seed}.pt")
        if os.path.exists(base_p): state = torch.load(base_p)
        else:
            L.set_seed(seed); base = L.MODELS[MAINM](); L.train(base, b_all, EPOCHS, lr=lr_for(MAINM)); state = base.state_dict()
        jobs = [j for j in [("L0 scale only", None), ("L1 physical recalibration", "phys"), ("L2 full fine-tune", "full"),
                ("L3 from scratch", "scratch"), ("Bernards-type (B1)", "B1"), ("GRU (B4)", "GRU"), ("HybridODE-MLP from scratch", "MLP"), ("Diffusion-type (B7)", "B7d")] if j[0] in os.environ.get("JOBS", j[0])]
        for label, how in jobs:
            key = (kind, label, 0, seed, "normal")
            if done(key): continue
            L.set_seed(seed)
            def acc(mm):                      # D2 is accumulation mode
                if getattr(mm, "kind", "").startswith("bh") and kind == "d2": mm.qdir = -1.0
                return mm
            if how in (None, "phys", "full"):
                m = acc(L.MODELS[MAINM]()); m.load_state_dict(state)
                if how == "phys":
                    for p in m.parameters(): p.requires_grad_(False)
                    for p in m.physical_params(): p.requires_grad_(True)
                    L.train(m, bcal, EPOCHS_D2, lr=1e-2, params=m.physical_params())
                elif how == "full": L.train(m, bcal, EPOCHS_D2, lr=lr_for(MAINM))
                m.to(L.DEVICE)
            elif how == "scratch": m = acc(L.MODELS[MAINM]()); L.train(m, bcal, EPOCHS_D2, lr=lr_for(MAINM))
            elif how == "B1": m = L.MODELS["Bernards-type (B1)"](); L.train(m, bcal, EPOCHS_D2, lr=1e-2)
            elif how == "GRU": m = L.MODELS["GRU (B4)"](); L.train(m, bcal, EPOCHS_D2)
            elif how == "MLP": m = L.MODELS["HybridODE-MLP (abl.)"](); L.train(m, bcal, EPOCHS_D2)
            elif how == "B7d": m = L.MODELS["Diffusion-type (B7)"](); L.train(m, bcal, EPOCHS_D2, lr=1e-2)
            record((kind,) + key[1:], m, bte, sc, test, tnames, extra); save(); log(stage, label, seed)
            torch.save(m.state_dict(), os.path.join(OD, "models", f"{label}_s{seed}.pt".replace(" ", "_"))); pickle.dump(sc, open(os.path.join(OD, "scaler.pkl"), "wb"))
log(stage, "finished")
