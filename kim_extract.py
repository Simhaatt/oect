"""Python port of the D2 authors' small-signal analysis (SourceCode_Small_Signal_Analysis.m, Kim et al. 2024) to get
their volumetric capacitance C*, mobility mu_AC and [mu C*] versus V_GS,DC for the D2 device, as the independent reference
for the physical-unit extraction (item 3). Filters: 4th-order Butterworth, zero-phase (MATLAB highpass() differs in detail).
Output: out/phys/kim_D2_reference.csv (binned on 10 mV of V_GS,DC)."""
import os, numpy as np, pandas as pd
from scipy import signal
RAW = "/mnt/user-data/uploads/oect/raw/D2_chalmers_smallsignal"
OUT = "/home/claude/oect/run/out/phys"; os.makedirs(OUT, exist_ok=True)
Lch, w, d, Lc = 20e-4, 100e-4, 36.12e-7, 100e-4                 # cm
A_act = (Lch + 2 * Lc) * w; A_ch = Lch * w; AF = A_ch / A_act
dTs, fAC = 1e-3, 10.0; Fs = 1 / dTs
def rd(f):
    x = pd.read_csv(os.path.join(RAW, f), sep="\t", header=0, names=["t", "v", "i"]).apply(pd.to_numeric, errors="coerce").dropna().to_numpy(copy=True)
    x[:, 2] *= 1e-3; x = x[np.argsort(x[:, 0])]; return x
GS, DS = rd("Raw_GS.txt"), rd("Raw_DS.txt")
t = np.arange(max(GS[0, 0], DS[0, 0]), min(GS[-1, 0], DS[-1, 0]), dTs)
vgs, igs = np.interp(t, GS[:, 0], GS[:, 1]), np.interp(t, GS[:, 0], GS[:, 2])
vds, ids = np.interp(t, DS[:, 0], DS[:, 1]), np.interp(t, DS[:, 0], DS[:, 2])
lp = signal.butter(4, fAC * 2, "low", fs=Fs, output="sos"); hp = signal.butter(4, fAC * 0.1, "high", fs=Fs, output="sos")
F = lambda x, s: signal.sosfiltfilt(s, x)
vgs, igs, vds, ids = (F(x, lp) for x in (vgs, igs, vds, ids))
ac = {k: F(x, hp) for k, x in dict(vgs=vgs, igs=igs, vds=vds, ids=ids).items()}
dc = dict(vgs=vgs - ac["vgs"], igs=igs - ac["igs"], vds=vds - ac["vds"], ids=ids - ac["ids"])
npts = int(round(1 / (dTs * fAC))); h = npts // 2; n = len(t)
# sliding one-cycle Fourier coefficient at 10 Hz (equivalent to the FFT bin of the drive)
k = np.exp(-2j * np.pi * fAC * np.arange(-h, h + 1) * dTs)
def coef(x): return np.convolve(x, k[::-1], "same") * 2 / (2 * h + 1)
cV, cG, cD = coef(ac["vgs"]), coef(ac["igs"]), coef(ac["ids"])
ph_g = np.angle(cG) - np.angle(cV); ph_d = np.angle(cD) - np.angle(cV); A_v = np.abs(cV)
igR, igI = np.abs(cG) * np.cos(ph_g), np.abs(cG) * np.sin(ph_g)
idR = np.abs(cD) * np.cos(ph_d) + igR / 2; idI = np.abs(cD) * np.sin(ph_d) + igI / 2   # gate/drain crosstalk removal, as in the source
C = (igI / (2 * np.pi * fAC)) / A_v; Cvol = C / (A_act * d)
gm = -idR / np.nanmedian(A_v); VD = np.mean(dc["vds"])
tau = ((igI / (2 * np.pi * fAC)) * AF) / idR; mu = -(Lch ** 2) / (VD * tau); uC = mu * Cvol
G = dc["ids"] / VD
sel = slice(40000, 400000)       # ROI as in the source (rows 40000-740000 of a 1 ms grid; the D2 record is 400 s)
D = pd.DataFrame(dict(t=t, vg=dc["vgs"], G=G, Cvol=Cvol, mu=mu, uC=uC, gm=gm))[sel]
D["vbin"] = (D.vg / 0.01).round() * 0.01
R = D.groupby("vbin")[["G", "Cvol", "mu", "uC", "gm"]].median().reset_index()
R.to_csv(os.path.join(OUT, "kim_D2_reference.csv"), index=False)
print("V_D =", VD, " max mu", np.nanmax(R.mu.values), "at", R.vbin.values[np.nanargmax(R.mu.values)])
print(R.iloc[::10].round(4).to_string())
