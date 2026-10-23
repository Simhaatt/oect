"""D5: Bisquert & Keene, Adv. Sci. 2025 (doi 10.1002/advs.202410393), data Zenodo 10.5281/zenodo.14000203 (CC BY 4.0).
PEDOT:PSS (PH1000 + 6% EG + 1% GOPS), d = 224 +- 10 nm, 100 mM NaCl, Ag/AgCl gate, Keysight B2902A, gate AC amplitude 25 mV.
Writes d5_ac.csv (device, L_um, W_um, Vd, f, |id|, |ig| in uA, plus the tabulated real/imag parts) and d5_transfer.csv."""
import io, numpy as np, pandas as pd
txt = open("/home/claude/oect/newdata/d5/d5.csv", encoding="utf-8").read().split("## ")
blk = {b.split("\n", 1)[0].strip(): b.split("\n", 1)[1] for b in txt if b}
rows = []
def add(dev, L, W, vd, f, mid, idpp, idp, mig, igp, igpp):
    for k in range(len(f)): rows.append(dict(device=dev, L_um=L, W_um=W, Vd=vd, f=f[k], mod_id=mid[k], id_re=idp[k], id_im=idpp[k], mod_ig=mig[k], ig_re=igp[k], ig_im=igpp[k]))
for key, vd in (("fig11 | Vd =.1", 0.1), ("fig11 | Vd 0.6", 0.6)):
    d = pd.read_csv(io.StringIO(blk[key]), header=None, skiprows=2).astype(float).values
    if vd == 0.1: f, mid, idpp, idp, mig, igp, igpp = (d[:, j] for j in (1, 2, 3, 4, 5, 6, 7))
    else:         f, mid, idpp, idp, mig, igp, igpp = (d[:, j] for j in (1, 2, 3, 4, 5, 6, 7))
    add("L800W100", 800, 100, vd, f, mid, idpp, idp, mig, igp, igpp)
d = pd.read_csv(io.StringIO(blk["fig12 | Sheet1"]), header=None, skiprows=2).astype(float).values
# seven 8-column blocks: (L100 W100), (L100 W200), (L100 W400), (L800 W100, 0.1 V), (L800 W100, 0.6 V), (L200 W100), (L400 W100); Fig. 12 legend
labs = [("L100W100", 100, 100, 0.1), ("L100W200", 100, 200, 0.1), ("L100W400", 100, 400, 0.1), ("L800W100_fig12", 800, 100, 0.1), ("L800W100_fig12", 800, 100, 0.6), ("L200W100", 200, 100, 0.1), ("L400W100", 400, 100, 0.1)]
for b, (dev, L, W, vd) in enumerate(labs):
    c = d[:, 8 * b: 8 * b + 8]; add(dev, L, W, vd, c[:, 1], c[:, 2], c[:, 3], c[:, 4], c[:, 5], c[:, 6], c[:, 7])
A = pd.DataFrame(rows); A.to_csv("d5_ac.csv", index=False)
# checks
A["mod_id_chk"] = np.hypot(A.id_re, A.id_im) / A.mod_id; A["mod_ig_chk"] = np.hypot(A.ig_re, A.ig_im) / A.mod_ig
print(A.groupby(["device", "Vd"]).agg(n=("f", "size"), fmin=("f", "min"), fmax=("f", "max"), id1=("mod_id", "first"), ig1=("mod_ig", "first"), chk_id=("mod_id_chk", "mean"), chk_ig=("mod_ig_chk", "mean")).round(4))
a = A[A.device == "L800W100"].reset_index(drop=True); b = A[A.device == "L800W100_fig12"].reset_index(drop=True)
print("fig11 vs fig12 L800 max |diff| mod_id, mod_ig:", float((a.mod_id - b.mod_id).abs().max()), float((a.mod_ig - b.mod_ig).abs().max()))
ph = np.degrees(np.angle((A.id_re + 1j * A.id_im) / (A.ig_re + 1j * A.ig_im))); print("phase(id/ig) min/max over all rows:", round(ph.min(), 3), round(ph.max(), 3))
t = pd.read_csv(io.StringIO(blk["fig3 | fig 3"]), header=None, skiprows=3)
T = pd.DataFrame(dict(Vg=t[0].astype(float), Id_01_mA=t[1].astype(float), gm_01=t[2].astype(float), Id_06_mA=t[4].astype(float), gm_06=t[5].astype(float), t_s=t[7].astype(float), Ig_01=t[9].astype(float), Ig_06=t[11].astype(float)))
T.to_csv("d5_transfer.csv", index=False); print(T.describe().loc[["count", "min", "max"]].round(4))
C = t[[14, 15]].dropna(); C.columns = ["Vg", "Cstar_F_cm3"]; C.to_csv("d5_cstar.csv", index=False); print(C.to_string(index=False))
