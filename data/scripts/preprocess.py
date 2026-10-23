"""Build the OECT Kaggle dataset from the raw Zenodo files.

Inputs (raw, as downloaded):
  D1  Zhang & Bisquert, Zenodo 17373839 (Dataset.zip, unzipped)  -> gate-step transients + transfer curves
  D1b Zhang, Rivera-Sierra & Bisquert, Zenodo 20662417, Figure S6 only (measured pulse trains)
  D2  Kim, Kimpel, Giovannitti, Mueller, Zenodo 11093663 (Raw_GS.txt, Raw_DS.txt)

Outputs (in OUT):
  traj_meta.csv           one row per trajectory
  traj_data.parquet       long table: traj_id, t, vg, vd, ig, id   (SI units: s, V, A)
  transfer_static.parquet D1 transfer curves (VG sweep, ID, IG where present)
  splits.json             fixed split definitions
  README.md               data card
  figures/*.png           audit plots
"""
import glob, json, os, re, shutil, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from b1500 import read_b1500

RAW = sys.argv[1] if len(sys.argv) > 1 else "../raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../oect_kaggle_dataset"
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

meta_rows, data_frames, static_frames = [], [], []

def add_traj(tid, df, **meta):
    df = df.copy(); df.insert(0, "traj_id", tid)
    data_frames.append(df)
    dt = np.diff(df["t"].values)
    meta_rows.append(dict(traj_id=tid, n_samples=len(df), t_start=float(df.t.iloc[0]), t_end=float(df.t.iloc[-1]),
                          dt_median=float(np.median(dt)), vd_nominal=meta.pop("vd_nominal"),
                          id_absmax=float(np.abs(df.id).max()), ig_absmax=float(np.abs(df.ig).max()), **meta))

# ---------------------------------------------------------------- D1 transients
d1_files = sorted(glob.glob(os.path.join(RAW, "D1", "Dataset", "Fig 2", "Transient*.csv")))
assert len(d1_files) == 6, d1_files
for f in d1_files:
    vd = float(re.search(r"Vd ([+-][0-9]*\.?[0-9]+)", f).group(1))
    names, a = read_b1500(f)[0]          # block 0 and block 1 are identical copies
    t = a[:, 0]
    # channel assignment: MeasResult1 is independent of Vd across the six files -> gate current;
    # MeasResult2 scales with Vd -> drain current.
    ig, idd = a[:, 1], a[:, 2]
    # Gate waveform is not stored in the file. Reconstructed from the file title ("Vg 0.3-0.5"),
    # the Readme (delta Vg = 0.2 V) and the gate-current spikes at t = 0 and t = 5 s:
    #   Vg = 0.3 V for 0 <= t < 5 s, 0.5 V for 5 <= t < 10 s; level before t = 0 assumed 0 V.
    vg = np.where(t < 5.0, 0.3, 0.5)
    tid = f"D1_Vd{vd:+.2f}"
    add_traj(tid, pd.DataFrame(dict(t=t, vg=vg, vd=np.full_like(t, vd), ig=ig, id=idd)),
             dataset="D1", lab="Bisquert (ITQ Valencia)", material="PEDOT:PSS", mode="depletion",
             waveform="gate steps 0->0.3 V (t=0, assumed) and 0.3->0.5 V (t=5 s)", vd_nominal=vd,
             vg_before_start=0.0, vg_reconstructed=True, channel_note="R1=gate, R2=drain (Vd-dependence)",
             source=os.path.relpath(f, RAW), measured=True, role="primary")

# ---------------------------------------------------------------- D1 static transfer curves
for f in sorted(glob.glob(os.path.join(RAW, "D1", "Dataset", "Fig 1", "Transfer*.csv")) +
                sorted(glob.glob(os.path.join(RAW, "D1", "Dataset", "Fig S6", "*.csv")))):
    vd = float(re.search(r"Vd ([+-]?[0-9.]+)V", f).group(1))
    names, a = read_b1500(f)[0]
    df = pd.DataFrame(a, columns=[n.upper() for n in names])
    df = df.rename(columns={"VGS": "vg", "VG": "vg", "ID": "id", "IG": "ig"})
    if "ig" not in df: df["ig"] = np.nan
    df["point"] = np.arange(len(df)); df["vd"] = vd
    df["sweep"] = np.where(df.point < len(df) // 2, "first_half", "second_half")
    df["source"] = os.path.relpath(f, RAW)
    static_frames.append(df[["source", "vd", "point", "sweep", "vg", "id", "ig"]])

# ---------------------------------------------------------------- D1b Figure S6 (measured pulse trains)
s6 = sorted(glob.glob(os.path.join(RAW, "D1b", "Dataset", "Figure S6", "*.csv")))
for f in s6:
    vd = float(re.search(r"Vd ([+-][0-9.]+)V", f).group(1))
    names, a = read_b1500(f)[0]
    t = a[:, 0]
    # Here MeasResult1 carries a Vd-dependent offset (drain) and MeasResult2 is Vd-independent with
    # spikes at every edge (gate). Opposite order to D1. Flagged as uncertain.
    idd, ig = a[:, 1], a[:, 2]
    # "Vg 0-0.5-0 ... 100ms 1.6s": 100 ms half-periods; gate current jumps up at t=0.1 s -> Vg high on [0.1,0.2) etc.
    k = np.floor((t + 1e-6) / 0.1).astype(int)
    vg = np.where(k % 2 == 1, 0.5, 0.0)
    tid = f"D1bS6_Vd{vd:+.1f}"
    add_traj(tid, pd.DataFrame(dict(t=t, vg=vg, vd=np.full_like(t, vd), ig=ig, id=idd)),
             dataset="D1b_S6", lab="Bisquert (ITQ Valencia)", material="PEDOT:PSS (assumed, not stated)",
             mode="depletion", waveform="gate pulse train 0/0.5 V, 100 ms half-period, 1.6 s", vd_nominal=vd,
             vg_before_start=0.0, vg_reconstructed=True,
             channel_note="R1=drain, R2=gate (inferred; UNCERTAIN - check with authors)",
             source=os.path.relpath(f, RAW), measured=True, role="optional_extra")

# ---------------------------------------------------------------- D2 Chalmers
ds = np.loadtxt(os.path.join(RAW, "D2", "Raw_DS.txt"))
gs = np.loadtxt(os.path.join(RAW, "D2", "Raw_GS.txt"))
t = ds[:, 0]
vg = np.interp(t, gs[:, 0], gs[:, 1]); ig = np.interp(t, gs[:, 0], gs[:, 2]) * 1e-3   # mA -> A
vd = ds[:, 1]; idd = ds[:, 2] * 1e-3
t = t - t[0]
add_traj("D2_sweep", pd.DataFrame(dict(t=t, vg=vg, vd=vd, ig=ig, id=idd)),
         dataset="D2", lab="Mueller (Chalmers)", material="p(g3TT-T2) (main device of the paper; not stated in README)",
         mode="accumulation", waveform="triangular Vg 0->-0.6->+0.4 (x2) at 10 mV/s + 10 mV 10 Hz sine; Vd ~10 mV",
         vd_nominal=0.0102, vg_before_start=float(vg[0]), vg_reconstructed=False,
         channel_note="measured Vg, Vd, Ig, Id (BioLogic, mA converted to A); GS interpolated onto DS time grid",
         source="D2/Raw_GS.txt + D2/Raw_DS.txt", measured=True, role="external")

meta = pd.DataFrame(meta_rows)
data = pd.concat(data_frames, ignore_index=True)
data[["t", "vg", "vd", "ig", "id"]] = data[["t", "vg", "vd", "ig", "id"]].astype("float64")
static = pd.concat(static_frames, ignore_index=True)

# ---------------------------------------------------------------- splits
d1_ids = [m for m in meta.traj_id if m.startswith("D1_")]
absvd = sorted({abs(float(x.split("Vd")[1])) for x in d1_ids})
splits = {
    "notes": "All splits are by whole trajectory. Fixed before any training.",
    "D1_leave_one_vd_out": [{"fold": i, "test": [x], "train": [y for y in d1_ids if y != x]} for i, x in enumerate(d1_ids)],
    "D1_leave_one_absvd_out": [{"fold": i, "test": [x for x in d1_ids if abs(float(x.split('Vd')[1])) == v],
                                 "train": [x for x in d1_ids if abs(float(x.split('Vd')[1])) != v]} for i, v in enumerate(absvd)],
    "D1_vg_extrapolation": {"train_window_s": [0.0, 5.0], "test_window_s": [5.0, 10.0], "trajectories": d1_ids,
                            "note": "train on the 0->0.3 V step, test on the unseen 0.3->0.5 V step"},
    "D2_external": {"recalibrate_window_s": [0.0, 200.0], "test_window_s": [200.0, 400.0], "trajectory": "D2_sweep",
                    "note": "first triangular cycle for recalibration, second cycle for test"},
    "D1bS6_extra": {"trajectories": [m for m in meta.traj_id if m.startswith("D1bS6")],
                    "note": "optional second device, same lab; channel assignment uncertain"},
}

# ---------------------------------------------------------------- write
meta.to_csv(os.path.join(OUT, "traj_meta.csv"), index=False)
data.to_parquet(os.path.join(OUT, "traj_data.parquet"), index=False)
static.to_parquet(os.path.join(OUT, "transfer_static.parquet"), index=False)
json.dump(splits, open(os.path.join(OUT, "splits.json"), "w"), indent=2)

# ---------------------------------------------------------------- audit figures
def fig_d1():
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for tid in d1_ids:
        d = data[data.traj_id == tid]
        ax[0].plot(d.t, d.id * 1e3, lw=.7, label=tid); ax[1].plot(d.t, d.ig * 1e3, lw=.7)
    ax[0].set_ylabel("I_d (mA)"); ax[1].set_ylabel("I_g (mA)"); ax[1].set_xlabel("t (s)"); ax[0].legend(ncol=3, fontsize=8)
    ax[0].set_title("D1: Vg 0.3 V (t<5 s) then 0.5 V; six drain biases"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "D1_transients.png"), dpi=110); plt.close(fig)
def fig_s6():
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for tid in splits["D1bS6_extra"]["trajectories"]:
        d = data[data.traj_id == tid]
        ax[0].plot(d.t, d.id * 1e3, lw=.6, label=tid); ax[1].plot(d.t, d.ig * 1e6, lw=.6)
    ax[0].set_ylabel("I_d (mA)"); ax[1].set_ylabel("I_g (uA)"); ax[1].set_xlabel("t (s)"); ax[0].legend(ncol=4, fontsize=7)
    ax[0].set_title("D1b Fig. S6: 0/0.5 V gate pulses (channel assignment uncertain)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "D1bS6_pulses.png"), dpi=110); plt.close(fig)
def fig_d2():
    d = data[data.traj_id == "D2_sweep"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(d.t, d.vg, lw=.3); ax[0].set_ylabel("V_g (V)")
    ax[1].plot(d.t, d.id * 1e6, lw=.3); ax[1].set_ylabel("I_d (uA)")
    ax[2].plot(d.t, d.ig * 1e9, lw=.3); ax[2].set_ylabel("I_g (nA)"); ax[2].set_xlabel("t (s)")
    ax[0].set_title("D2 (Chalmers): triangular sweep + 10 Hz sine, Vd = 10 mV"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "D2_sweep.png"), dpi=110); plt.close(fig)
def fig_static():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in static.groupby("source"):
        ax.plot(g.vg, g.id * 1e3, lw=.8, label=f"{os.path.basename(src)[:40]}")
    ax.set_xlabel("V_g (V)"); ax.set_ylabel("I_d (mA)"); ax.legend(fontsize=6); ax.set_title("D1 transfer curves")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "D1_transfer.png"), dpi=110); plt.close(fig)
for fn in (fig_d1, fig_s6, fig_d2, fig_static): fn()

print(meta[["traj_id", "n_samples", "dt_median", "t_end", "vd_nominal", "id_absmax", "ig_absmax", "role"]].to_string())
print("rows", len(data), "static rows", len(static))
