
import os, glob, json, math, time, random, itertools, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings("ignore")

QUICK = os.environ.get("QUICK","0")=="1"                      # True: smoke test only
SEEDS = [int(x) for x in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else ([0] if QUICK else [0, 1, 2])
EPOCHS = 40 if QUICK else 600      # D1 training epochs (full-batch)
EPOCHS_D2 = 10 if QUICK else 300   # D2 recalibration / fine-tune epochs
RUN_ABLATIONS = True               # False drops the "(abl.)" models from the D1 comparison (saves ~40% of D1 time)
RUN_D2 = True
RUN_S6 = True
LAMBDA_IG = 1.0                    # weight of gate-current loss (main model and baselines)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("NTHREADS","1")))
torch.set_default_dtype(torch.float32)
print("device:", DEVICE, "| torch", torch.__version__)




def find_data_dir(marker="traj_meta.csv"):
    roots = ["/kaggle/input", os.getcwd(), os.path.dirname(os.getcwd()), "/content", "/mnt/data"]
    for r in roots:
        if not os.path.isdir(r): continue
        hits = glob.glob(os.path.join(r, "**", marker), recursive=True)
        if hits:
            hits.sort(key=len)
            return os.path.dirname(hits[0])
    raise FileNotFoundError(f"{marker} not found. Attach the OECT dataset to the notebook.")

DATA_DIR = find_data_dir()
OUT_DIR = os.environ.get("OUT_DIR", "/home/claude/oect/run/out")
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(os.path.join(OUT_DIR, "figs"), exist_ok=True)
print("DATA_DIR:", DATA_DIR); print("OUT_DIR :", OUT_DIR)

meta = pd.read_csv(os.path.join(DATA_DIR, "traj_meta.csv"))
data = pd.read_parquet(os.path.join(DATA_DIR, "traj_data.parquet"))
splits = json.load(open(os.path.join(DATA_DIR, "splits.json")))
display_cols = ["traj_id", "dataset", "material", "mode", "n_samples", "dt_median", "t_end", "vd_nominal", "role"]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)




def log_bins(n, n_bins):
    """Integer bin edges 0..n, log-spaced in index, unique."""
    e = np.unique(np.round(np.geomspace(1, n + 1, n_bins + 1) - 1).astype(int))
    e[0] = 0; e[-1] = n
    return np.unique(e)

def resample_steps(df, n_bins_per_seg=100):
    """For piecewise-constant gate data: split at V_g changes, log bins inside each segment."""
    t, vg, vd, ig, idd = (df[c].values for c in ["t", "vg", "vd", "ig", "id"])
    dt_raw = np.median(np.diff(t))
    change = np.flatnonzero(np.abs(np.diff(vg)) > 1e-9) + 1
    seg_edges = np.r_[0, change, len(t)]
    rows = []
    for a, b in zip(seg_edges[:-1], seg_edges[1:]):
        for i0, i1 in zip(*(lambda e: (e[:-1], e[1:]))(a + log_bins(b - a, n_bins_per_seg))):
            if i1 <= i0: continue
            rows.append((t[i0] - dt_raw / 2, (i1 - i0) * dt_raw, vg[i0], vd[i0:i1].mean(), ig[i0:i1].mean(), idd[i0:i1].mean()))
    r = np.array(rows)
    return dict(t0=r[:, 0], dt=r[:, 1], vg=r[:, 2], vd=r[:, 3], ig=r[:, 4], id=r[:, 5])

def resample_uniform(df, bin_s):
    t = df.t.values; dt_raw = np.median(np.diff(t)); k = max(1, int(round(bin_s / dt_raw)))
    n = (len(t) // k) * k
    f = lambda c: df[c].values[:n].reshape(-1, k).mean(1)
    return dict(t0=t[:n:k] - dt_raw / 2, dt=np.full(n // k, k * dt_raw), vg=f("vg"), vd=f("vd"), ig=f("ig"), id=f("id"))

def get_traj(tid): return data[data.traj_id == tid].reset_index(drop=True)

SEQ = {}
for tid in meta.traj_id:
    if tid.startswith("D1_") or tid.startswith("D1bS6"):
        SEQ[tid] = resample_steps(get_traj(tid), n_bins_per_seg=100 if tid.startswith("D1_") else 40)
for k, v in list(SEQ.items())[:1] + [x for x in SEQ.items() if x[0].startswith("D1bS6")][:1]:
    print(k, "steps:", len(v["dt"]), "min dt %.1e max dt %.2f" % (v["dt"].min(), v["dt"].max()))




VG0 = float(os.environ.get("VG0", "0.0"))   # assumed D1 gate level before t = 0 (robustness check varies it)
D1_VG_RANGE = (min(VG0, 0.0), max(VG0, 0.5))   # applied gate levels in D1
VD_REF = 0.4   # fixed V_d normalisation (V) for every dataset: V_d is a known applied input, so a fixed scale leaks nothing

class Scaler:
    """V_g range: from the applied waveform (incl. the level before t=0) of the given sequences, or `vg_range`.
    Current scales: max |I| over the given (training) sequences only."""
    def __init__(self, seqs, vg_range=None):
        vg = np.concatenate([np.r_[s["vg"], s.get("vg_init", s["vg"][0])] for s in seqs])
        lo, hi = vg_range if vg_range is not None else (vg.min(), vg.max())
        self.vg_c, self.vg_r = float((hi + lo) / 2), float(max((hi - lo) / 2, 0.05))
        self.vd_r = VD_REF
        self.vd_s = float(max(np.abs(np.concatenate([s["vd"] for s in seqs])).max(), 1e-3))   # dataset drain-bias scale (training only)
        self.id_s = float(np.abs(np.concatenate([s["id"] for s in seqs])).max())
        self.ig_s = float(np.abs(np.concatenate([s["ig"] for s in seqs])).max())
    def __repr__(self): return f"Scaler(vg_c={self.vg_c:.3g}, vg_r={self.vg_r:.3g}, vd_r={self.vd_r:.3g}, id_s={self.id_s:.3g}, ig_s={self.ig_s:.3g})"

def make_batch(seqs, sc, mask_from=None, per_seq_weight=True):
    """Pad sequences to common length. Returns dict of tensors [B, T]."""
    T = max(len(s["dt"]) for s in seqs); B = len(seqs)
    out = {k: np.zeros((B, T), np.float32) for k in ["dt", "vg", "vd", "ig", "id", "mask", "vgn", "vdn"]}
    out["vg_init"] = np.zeros((B,), np.float32)
    for b, s in enumerate(seqs):
        n = len(s["dt"])
        out["dt"][b, :n] = s["dt"]; out["dt"][b, n:] = 1e-3
        for k in ["vg", "vd", "ig", "id"]: out[k][b, :n] = s[k]; out[k][b, n:] = s[k][-1] if k in ("vg", "vd") else 0
        out["mask"][b, :n] = 1
        if mask_from is not None: out["mask"][b, :mask_from] = 0
        out["vg_init"][b] = s.get("vg_init", s["vg"][0])
    out["vgn"] = (out["vg"] - sc.vg_c) / sc.vg_r; out["vdn"] = out["vd"] / sc.vd_r; out["vg_r"] = np.float32(sc.vg_r); out["vd_s"] = np.float32(getattr(sc, "vd_s", 1.0))
    out["vg_init_n"] = (out["vg_init"] - sc.vg_c) / sc.vg_r
    out["ig_n"] = out["ig"] / sc.ig_s; out["id_n"] = out["id"] / sc.id_s
    # loss weights: 1/variance of each sequence's target (loss = mean over sequences of 1 - R^2),
    # or uniform (per_seq_weight=False, used for the D2 windows where a single window has little variance)
    for k in ["id", "ig"]:
        if per_seq_weight:
            v = np.array([out[k + "_n"][b][out["mask"][b] > 0].var() for b in range(B)])
            out["w_" + k] = (1.0 / np.maximum(v, 1e-6)).astype(np.float32)
        else:
            out["w_" + k] = np.full(B, 1.0 / max(out[k + "_n"][out["mask"] > 0].var(), 1e-6), np.float32)
    return {k: torch.tensor(v, device=DEVICE) for k, v in out.items()}

for tid in SEQ:
    if tid.startswith("D1_"): SEQ[tid]["vg_init"] = VG0           # level before t = 0 (assumed, see data card)
    if tid.startswith("D1bS6"): SEQ[tid]["vg_init"] = 0.0




class KANLayer(nn.Module):
    def __init__(self, d_in, d_out, grid=5, order=3, scale_noise=0.05):
        super().__init__()
        self.d_in, self.d_out, self.order = d_in, d_out, order
        h = 2.0 / grid
        g = torch.arange(-order, grid + order + 1, dtype=torch.float32) * h - 1.0
        self.register_buffer("grid", g.expand(d_in, -1).contiguous())
        self.base_w = nn.Parameter(torch.empty(d_out, d_in)); nn.init.kaiming_uniform_(self.base_w, a=math.sqrt(5))
        self.spline_w = nn.Parameter(torch.randn(d_out, d_in, grid + order) * scale_noise / math.sqrt(d_in))
    def reg(self, lam_smooth, lam_l2):
        """Penalty on spline coefficients: squared second differences (curvature) + L2.
        Pulls coefficients in input regions never visited in training to zero, so the edge falls back to the
        smooth base term there instead of keeping random initial values."""
        c = self.spline_w
        return lam_smooth * ((c[..., 2:] - 2 * c[..., 1:-1] + c[..., :-2]) ** 2).sum() + lam_l2 * (c ** 2).sum()
    def bsplines(self, x):                        # x [N, d_in] -> [N, d_in, grid+order]
        g = self.grid; x = x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            b = (x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * b[..., :-1] + \
                (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[..., 1:]
        return b
    def forward(self, x):
        sh = x.shape[:-1]; x = x.reshape(-1, self.d_in)
        y = F.linear(F.silu(x), self.base_w) + torch.einsum("nik,oik->no", self.bsplines(x), self.spline_w)
        return y.reshape(*sh, self.d_out)
    def edge_curve(self, i, o, xs):               # univariate function on edge i -> o
        x = torch.zeros(len(xs), self.d_in, device=xs.device); x[:, i] = xs
        b = self.bsplines(x)[:, i, :]
        return F.silu(xs) * self.base_w[o, i] + b @ self.spline_w[o, i]

class KAN(nn.Module):
    def __init__(self, dims, squash=True, noise=0.05):
        super().__init__(); self.layers = nn.ModuleList([KANLayer(a, b, scale_noise=noise) for a, b in zip(dims[:-1], dims[1:])]); self.squash = squash
    def forward(self, x):
        if self.squash: x = torch.tanh(x)
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1: x = torch.tanh(x)
        return x

def MLP(dims, act=nn.SiLU):
    L = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        L.append(nn.Linear(a, b))
        if i < len(dims) - 2: L.append(act())
    return nn.Sequential(*L)

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)




class HybridODE(nn.Module):
    def __init__(self, kind="kan", n_states=3, hidden=4, use_res=True, leak_vd=False, spline_reg=None, spline_noise=0.05, veff=False, vd_norm=False):
        super().__init__()
        self.kind, self.ns, self.use_res, self.leak_vd, self.veff = kind, n_states, use_res, leak_vd, veff
        # veff: the ionic networks see only the effective gate-channel voltage V_g - alpha*V_d (Bernards: alpha = 1/2),
        # and the drain-current correction is proportional to V_d. V_d then enters only through physically motivated paths.
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.vd_norm = vd_norm            # ohmic term uses V_d / (dataset V_d scale) so conductance parameters are O(1) for any device
        self.spline_reg = spline_reg                      # None or (lam_smooth, lam_l2)
        net = (lambda di, do: KAN([di, hidden, do], noise=spline_noise)) if kind == "kan" else (lambda di, do: MLP([di, 16, 16, do]))
        self.f_res = None
        if kind in ("kan", "mlp"):
            self.f_eq = net(2, n_states); self.f_k = net(3, n_states)
            self.f_res = net(2, 1) if use_res else None
        elif kind == "bernards":
            self.eq_lin = nn.Linear(2, n_states)
        elif kind == "bisquert":
            self.EV = nn.Parameter(torch.tensor(1.5)); self.lkT = nn.Parameter(torch.tensor(math.log(0.5)))
            self.eq_a = nn.Parameter(torch.tensor(0.5))
        elif kind == "compact":
            # closed-form multi-branch compact model: s_eq,i = b_i + a_i*sigmoid((u - v_i)/w_i), tau_i = exp(c_i + d_i*u)
            self.cm_a = nn.Parameter(torch.full((n_states,), 0.5)); self.cm_b = nn.Parameter(torch.zeros(n_states))
            self.cm_v = nn.Parameter(torch.linspace(-0.3, 0.3, n_states)); self.cm_lw = nn.Parameter(torch.full((n_states,), math.log(0.5)))
            self.cm_c = nn.Parameter(-torch.log(torch.logspace(2, 2 - (n_states - 1), n_states))); self.cm_d = nn.Parameter(torch.zeros(n_states))
        elif kind == "diffusion":
            # finite-length ion diffusion into the film (reflecting back face), modal expansion:
            # mode n has weight 8/((2n-1)^2 pi^2) and rate kappa(V_g)*(2n-1)^2 pi^2/4, kappa = D/L^2.
            # mode 0 is a series RC (double-layer / electrolyte resistance) branch.
            nm = n_states - 1; nn_ = torch.arange(1, nm + 1, dtype=torch.float32)
            w = 8 / ((2 * nn_ - 1) ** 2 * math.pi ** 2); self.register_buffer("dif_w", w / w.sum())
            self.register_buffer("dif_lam", (2 * nn_ - 1) ** 2 * math.pi ** 2 / 4)
            self.dif_a = nn.Parameter(torch.tensor(0.5)); self.dif_v0 = nn.Parameter(torch.tensor(0.0)); self.dif_lw = nn.Parameter(torch.tensor(math.log(0.5)))
            self.dif_c0 = nn.Parameter(torch.tensor(math.log(1.0))); self.dif_c1 = nn.Parameter(torch.tensor(0.0))
            self.rc_a = nn.Parameter(torch.tensor(0.1)); self.log_krc = nn.Parameter(torch.tensor(math.log(100.0)))
        # branch rate constants initialised log-spaced (fast ... slow): 100, 10, 1 1/s
        self.log_kref = nn.Parameter(torch.log(torch.logspace(2, 2 - (n_states - 1), n_states)))
        self.log_C = nn.Parameter(torch.zeros(n_states) - 1.0)
        self.g0 = nn.Parameter(torch.tensor(0.0)); self.g1 = nn.Parameter(torch.zeros(n_states))
        self.f_logit = nn.Parameter(torch.tensor(0.0)); self.f_vd = nn.Parameter(torch.tensor(0.0))
        self.leak = nn.Parameter(torch.zeros(4 if leak_vd else 2))   # offset, V_g slope [, V_d slope, V_g*V_d]
        self.res_scale = nn.Parameter(torch.tensor(0.1))
        # recalibration hooks (identity by default): affine on normalised V_g, used for transfer
        self.vg_a = nn.Parameter(torch.tensor(1.0)); self.vg_b = nn.Parameter(torch.tensor(0.0))

    def leak_current(self, vgn, vdn):
        l = self.leak[0] + self.leak[1] * vgn
        if self.leak_vd: l = l + self.leak[2] * vdn + self.leak[3] * vgn * vdn
        return l

    def reg_loss(self):
        if self.spline_reg is None or self.kind != "kan": return None
        return sum(m.reg(*self.spline_reg) for m in self.modules() if isinstance(m, KANLayer))

    def physical_params(self):
        return [self.log_kref, self.log_C, self.g0, self.g1, self.f_logit, self.f_vd, self.leak, self.res_scale, self.vg_a, self.vg_b, self.alpha]

    def s_eq(self, vgn, vdn):
        x = torch.stack([vgn, vdn], -1)
        if self.kind in ("kan", "mlp"): return torch.tanh(self.f_eq(x))
        if self.kind == "bernards": return self.eq_lin(x)
        if self.kind == "compact":
            u = vgn.unsqueeze(-1)
            return self.cm_b + self.cm_a * torch.sigmoid((u - self.cm_v) / self.cm_lw.exp())
        if self.kind == "diffusion":
            seq = self.dif_a * torch.sigmoid((vgn - self.dif_v0) / self.dif_lw.exp())
            return torch.cat([(self.rc_a * seq).unsqueeze(-1), seq.unsqueeze(-1) * self.dif_w], -1)
        u = vgn                                                     # bisquert-type
        return self.eq_a * F.relu((self.EV - u) / self.lkT.exp()).pow(1.5).unsqueeze(-1).expand(*u.shape, self.ns)

    def rate(self, vgn, vdn, s):
        kref = self.log_kref.exp()
        if self.kind in ("kan", "mlp"):
            return kref * F.softplus(self.f_k(torch.cat([torch.stack([vgn, vdn], -1), s.mean(-1, keepdim=True)], -1)) + 0.5413)
        if self.kind == "compact":
            return torch.exp(-(self.cm_c + self.cm_d * vgn.unsqueeze(-1)))
        if self.kind == "diffusion":
            kap = torch.exp(self.dif_c0 + self.dif_c1 * vgn).unsqueeze(-1)
            return torch.cat([self.log_krc.exp().expand(*vgn.shape, 1), kap * self.dif_lam], -1)
        return kref.expand(*vgn.shape, self.ns)

    def forward(self, b, return_state=False):
        vgn = b["vgn"] * self.vg_a + self.vg_b; vdn = b["vdn"]; vd = b["vd"]; dt = b["dt"]
        vg0 = b["vg_init_n"] * self.vg_a + self.vg_b
        vdn_true = vdn
        if self.veff:
            vgn = vgn - self.alpha * vd / b["vg_r"]; vg0 = vg0 - self.alpha * vd[:, 0] / b["vg_r"]
            if self.veff != "both": vdn = torch.zeros_like(vdn)
        s = self.s_eq(vg0, vdn[:, 0])                                   # start from equilibrium at the prior level
        seq_all = self.s_eq(vgn, vdn)                                   # [B,T,ns]; does not depend on the state
        hold_k = self.kind not in ("kan", "mlp")
        k_all = self.rate(vgn, vdn, None) if hold_k else None
        ss = [s]
        for t in range(dt.shape[1]):                                    # only the rate network runs inside the loop
            seq = seq_all[:, t]; k = k_all[:, t] if hold_k else self.rate(vgn[:, t], vdn[:, t], s)
            s = seq + (s - seq) * torch.exp(-k * dt[:, t:t + 1]); ss.append(s)
        S = torch.stack(ss, 1)                                          # [B,T+1,ns]
        C = self.log_C.exp(); f = torch.sigmoid(self.f_logit + self.f_vd * vdn_true)
        g1 = self.g1
        if self.kind == "diffusion": C = C[:1].expand(self.ns); g1 = self.g1[:1].expand(self.ns)   # one capacitance, one conductance slope
        ich = ((S[:, 1:] - S[:, :-1]) * C).sum(-1) / dt                 # interval-mean charging current (scaled)
        sbar = 0.5 * (S[:, 1:] + S[:, :-1])
        ig = ich + self.leak_current(vgn, vdn_true)
        vdo = vd / b["vd_s"] if self.vd_norm else vd
        idd = vdo * (self.g0 + (g1 * sbar).sum(-1)) - f * ich
        if self.f_res is not None:
            if self.veff: idd = idd + self.res_scale * vdo * self.f_res(torch.stack([sbar.mean(-1), vgn], -1)).squeeze(-1)
            else: idd = idd + self.res_scale * self.f_res(torch.stack([sbar.mean(-1), vdn], -1)).squeeze(-1)
        out = dict(ig=ig, id=idd)
        if return_state: out["s"] = S[:, 1:]
        return out




def seq_features(b):
    dvg = torch.diff(b["vgn"], dim=1, prepend=b["vg_init_n"].unsqueeze(1))
    return torch.stack([b["vgn"], b["vdn"], torch.log10(b["dt"]) / 3 + 1, dvg], -1)

class StaticMLP(nn.Module):
    def __init__(self): super().__init__(); self.net = MLP([2, 64, 64, 2])
    def forward(self, b):
        y = self.net(torch.stack([b["vgn"], b["vdn"]], -1)); return dict(ig=y[..., 0], id=y[..., 1])

class GRUModel(nn.Module):
    def __init__(self, h=48):
        super().__init__(); self.gru = nn.GRU(4, h, batch_first=True); self.out = nn.Linear(h, 2)
    def forward(self, b):
        y = self.out(self.gru(seq_features(b))[0]); return dict(ig=y[..., 0], id=y[..., 1])

class KANGRU(nn.Module):
    def __init__(self, h=16):
        super().__init__(); self.h = h
        self.zr = KAN([4 + h, 2 * h], squash=True); self.n = KAN([4 + h, h], squash=True); self.out = nn.Linear(h, 2)
    def forward(self, b):
        x = seq_features(b); B, T, _ = x.shape; hcur = torch.zeros(B, self.h, device=x.device); ys = []
        for t in range(T):
            u = torch.cat([x[:, t], hcur], -1)
            z, r = torch.clamp(0.5 * (self.zr(u) + 1), 0, 1).chunk(2, -1)
            n = torch.clamp(self.n(torch.cat([x[:, t], r * hcur], -1)), -1, 1)
            hcur = (1 - z) * n + z * hcur; ys.append(self.out(hcur))
        y = torch.stack(ys, 1); return dict(ig=y[..., 0], id=y[..., 1])

class LatentODE(nn.Module):
    def __init__(self, d=4):
        super().__init__(); self.d = d
        self.f_eq = MLP([2, 32, d]); self.f_k = MLP([2 + d, 32, d]); self.dec = MLP([d + 2, 32, 2])
        self.log_kref = nn.Parameter(torch.log(torch.ones(d) * 10.0))
    def forward(self, b):
        vgn, vdn, dt = b["vgn"], b["vdn"], b["dt"]
        s = torch.tanh(self.f_eq(torch.stack([b["vg_init_n"], vdn[:, 0]], -1))); ys = []
        for t in range(dt.shape[1]):
            x = torch.stack([vgn[:, t], vdn[:, t]], -1)
            seq = torch.tanh(self.f_eq(x)); k = self.log_kref.exp() * F.softplus(self.f_k(torch.cat([x, s], -1)))
            s_new = seq + (s - seq) * torch.exp(-k * dt[:, t:t + 1])
            ys.append(self.dec(torch.cat([0.5 * (s + s_new), x], -1))); s = s_new
        y = torch.stack(ys, 1); return dict(ig=y[..., 0], id=y[..., 1])

SPLINE_REG = tuple(float(x) for x in os.environ.get("SPLINE_REG", "1e-3,1e-4").split(","))
MODELS = {
    "HybridODE-KAN (main)":            lambda: HybridODE("kan", n_states=3),
    "HybridODE-KAN 1-branch (abl.)":   lambda: HybridODE("kan", n_states=1),
    "HybridODE-KAN 4-branch (var.)":   lambda: HybridODE("kan", n_states=4),
    "HybridODE-KAN 4b smooth (v2)":    lambda: HybridODE("kan", n_states=4, spline_reg=SPLINE_REG, spline_noise=0.0),
    "HybridODE-KAN 4b leakVd (v2)":    lambda: HybridODE("kan", n_states=4, leak_vd=True),
    "HybridODE-KAN 4b smooth+leakVd (v2)": lambda: HybridODE("kan", n_states=4, leak_vd=True, spline_reg=SPLINE_REG, spline_noise=0.0),
    "HybridODE-KAN 4b Veff (v2)":      lambda: HybridODE("kan", n_states=4, veff=True),
    "HybridODE-KAN 4b Veff+leakVd (v2)": lambda: HybridODE("kan", n_states=4, veff=True, leak_vd=True),
    "HybridODE-KAN 4b Veff+leakVd+smooth (v2)": lambda: HybridODE("kan", n_states=4, veff=True, leak_vd=True, spline_reg=SPLINE_REG, spline_noise=0.0),
    "HybridODE-MLP 4b Veff (v2)":      lambda: HybridODE("mlp", n_states=4, veff=True),
    "HybridODE-KAN 4b Veff+Vd (v2)":   lambda: HybridODE("kan", n_states=4, veff="both"),
    "HybridODE-KAN 4b Veff (v3)":      lambda: HybridODE("kan", n_states=4, veff=True, vd_norm=True),
    "Compact closed-form 4b Veff (C1)": lambda: HybridODE("compact", n_states=4, use_res=False, veff=True, vd_norm=True),
    "Diffusion-type (B7)":             lambda: HybridODE("diffusion", n_states=9, use_res=False, veff=True, vd_norm=True),
    "Diffusion-type, no Veff (B7b)":   lambda: HybridODE("diffusion", n_states=9, use_res=False, veff=False, vd_norm=True),
    "HybridODE-KAN 4b Veff+Vd (v3)":   lambda: HybridODE("kan", n_states=4, veff="both", vd_norm=True),
    "HybridODE-MLP 4b Veff (v3)":      lambda: HybridODE("mlp", n_states=4, veff=True, vd_norm=True),
    "HybridODE-MLP (abl.)":            lambda: HybridODE("mlp", n_states=3),
    "HybridODE-KAN no-Ig loss (abl.)": lambda: HybridODE("kan", n_states=3),
    "HybridODE-KAN no-res (abl.)":     lambda: HybridODE("kan", n_states=3, use_res=False),
    "Bernards-type (B1)":              lambda: HybridODE("bernards", n_states=1, use_res=False),
    "Bisquert-type (B2)":              lambda: HybridODE("bisquert", n_states=1, use_res=False),
    "Static MLP (B3)":                 StaticMLP,
    "GRU (B4)":                        GRUModel,
    "Bounded KAN-GRU (B5)":            KANGRU,
    "Latent ODE (B6)":                 LatentODE,
}





def loss_fn(out, b, lam_ig=LAMBDA_IG):
    """Mean over sequences of the variance-normalised MSE (= mean of 1 - R^2 when weights are per sequence)."""
    m = b["mask"]; n = m.sum(1).clamp(min=1)
    l_id = ((((out["id"] - b["id_n"]) ** 2) * m).sum(1) / n * b["w_id"]).mean()
    l_ig = ((((out["ig"] - b["ig_n"]) ** 2) * m).sum(1) / n * b["w_ig"]).mean()
    L = l_id + lam_ig * l_ig
    if "ac_n" in b and AC_WEIGHT > 0:      # AC part = signal minus its moving average over one drive period
        k = int(b["ac_n"]); ker = torch.ones(1, 1, k, device=m.device) / k
        def ac(x): return x - F.conv1d(F.pad(x.unsqueeze(1), (k // 2, k - 1 - k // 2), mode="replicate"), ker).squeeze(1)
        for q, lam in (("id", 1.0), ("ig", lam_ig)):
            e_t, e_p = ac(b[q + "_n"]), ac(out[q]); v = ((e_t ** 2) * m).sum() / m.sum()
            L = L + AC_WEIGHT * lam * (((e_p - e_t) ** 2) * m).sum() / m.sum() / v.clamp(min=1e-12)
    return L, l_id.item(), l_ig.item()

AC_WEIGHT = float(os.environ.get("AC_WEIGHT", "0"))

def train(model, b_train, epochs, lr=3e-3, lam_ig=LAMBDA_IG, params=None, verbose=False, lr_phys=2e-2):
    model.to(DEVICE)
    if params is None and hasattr(model, "physical_params"):
        phys = {id(p) for p in model.physical_params()}
        groups = [dict(params=[p for p in model.parameters() if id(p) in phys], lr=lr_phys),
                  dict(params=[p for p in model.parameters() if id(p) not in phys], lr=lr)]
        opt = torch.optim.Adam([g for g in groups if g["params"]])
    else:
        opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0)
    hist = []; t0 = time.time()
    for ep in range(epochs):
        opt.zero_grad(); out = model(b_train); L, lid, lig = loss_fn(out, b_train, lam_ig)
        if hasattr(model, "reg_loss"):
            rg = model.reg_loss()
            if rg is not None: L = L + rg
        if not torch.isfinite(L): print("non-finite loss, stopping"); break
        L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        hist.append((L.item(), lid, lig))
        if verbose and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1): print(f"  ep {ep:4d} loss {L.item():.4e} (Id {lid:.3e}, Ig {lig:.3e})")
    return dict(hist=hist, sec_per_epoch=(time.time() - t0) / max(1, len(hist)))

def r2(y, yh, w=None):
    w = np.ones_like(y) if w is None else w
    ss_res = (w * (y - yh) ** 2).sum(); ss_tot = (w * (y - np.average(y, weights=w)) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

@torch.no_grad()
def predict(model, b, sc):
    model.eval(); out = model(b); model.train()
    return out["id"].cpu().numpy() * sc.id_s, out["ig"].cpu().numpy() * sc.ig_s

def metrics_per_traj(model, b, sc, names):
    pid, pig = predict(model, b, sc); rows = []
    for i, nm in enumerate(names):
        m = b["mask"][i].cpu().numpy() > 0; w = b["dt"][i].cpu().numpy()[m]
        y_id, y_ig = b["id"][i].cpu().numpy()[m], b["ig"][i].cpu().numpy()[m]
        rows.append(dict(traj=nm, R2_id=r2(y_id, pid[i][m]), R2_ig=r2(y_ig, pig[i][m]),
                         R2_id_timew=r2(y_id, pid[i][m], w), R2_ig_timew=r2(y_ig, pig[i][m], w),
                         RMSE_id_A=float(np.sqrt(np.mean((y_id - pid[i][m]) ** 2))),
                         RMSE_ig_A=float(np.sqrt(np.mean((y_ig - pig[i][m]) ** 2)))))
    return rows



MAIN = "HybridODE-KAN (main)"
D1_IDS = sorted([t for t in SEQ if t.startswith("D1_")])
