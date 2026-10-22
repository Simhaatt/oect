import os, sys, time, numpy as np
import oect_lib as L
name = sys.argv[1]; folds = [int(x) for x in sys.argv[2].split(",")]
for fi in folds:
    fold = L.splits["D1_leave_one_absvd_out"][fi]; tr, te = fold["train"], fold["test"]
    sc = L.Scaler([L.SEQ[t] for t in tr], vg_range=L.D1_VG_RANGE); btr = L.make_batch([L.SEQ[t] for t in tr], sc)
    bte = L.make_batch([L.SEQ[t] for t in te], sc)
    L.set_seed(0); m = L.MODELS[name](); t0 = time.time(); L.train(m, btr, L.EPOCHS, lr=1e-2 if name.startswith(("Diff","Compact")) else 3e-3)
    rows = L.metrics_per_traj(m, bte, sc, te)
    tr_rows = L.metrics_per_traj(m, btr, sc, tr)
    print(f"{name} REG={os.environ.get('SPLINE_REG')} fold{fi} {time.time()-t0:.0f}s TEST", [(r['traj'], round(r['R2_id'],3), round(r['R2_ig'],3), f"{100*r['RMSE_id_A']/(np.ptp(L.SEQ[r['traj']]['id'])):.1f}%") for r in rows],
          "TRAIN mean R2id %.3f R2ig %.3f" % (np.mean([r['R2_id'] for r in tr_rows]), np.mean([r['R2_ig'] for r in tr_rows])), flush=True)
