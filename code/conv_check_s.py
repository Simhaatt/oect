"""Does the original parameterisation also lower the loss when trained further (same 200 epochs, Adam lr 1e-3, no schedule)?"""
import os, pickle, numpy as np, torch, oect_lib as L
NAME="Compact closed-form sym K3 symshare (C1s)"
def go(m, b, label):
    with torch.no_grad(): l0=float(L.loss_fn(m(b), b)[0])
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    for ep in range(200):
        opt.zero_grad(); l=L.loss_fn(m(b), b)[0]; l.backward(); opt.step()
    with torch.no_grad(): l1=float(L.loss_fn(m(b), b)[0])
    print(label, f"loss {l0:.5f} -> {l1:.5f} ({(l1-l0)/l0:+.3f})", flush=True)
sc=pickle.load(open("../out/interp_c1sk3sT/scaler.pkl","rb")); m=L.MODELS[NAME](); m.load_state_dict(torch.load("../out/interp_c1sk3sT/models/main_all_s0.pt"))
go(m, L.make_batch([L.SEQ[t] for t in L.D1_IDS], sc), "D1")
for g in "AB":
    sc=pickle.load(open(f"../out/p3vd_c1sk3s/models/{g}_scaler.pkl","rb")); m=L.MODELS[NAME](); m.load_state_dict(torch.load(f"../out/p3vd_c1sk3s/models/{NAME}_{g}_s0.pt".replace(" ","_")))
    trn=[k for k in L.P3 if k.startswith(f"D3{g}") and ("0.05" in k or "0.10" in k)]; go(m, L.make_batch([L.P3[t] for t in trn], sc), "D3"+g)
