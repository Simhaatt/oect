
import os, glob, json, math, time, random, itertools, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings("ignore")

QUICK = os.environ.get("QUICK","0")=="1"                      # True: smoke test only
SEEDS = [int(x) for x in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else ([0] if QUICK else [0, 1, 2])
EPOCHS = int(os.environ.get("EPOCHS", 40 if QUICK else 600))      # D1 training epochs (full-batch)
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

DATA_DIR = os.environ.get("OECT_DATA") or (os.path.abspath("../data/processed") if os.path.isfile("../data/processed/traj_meta.csv") else find_data_dir())
OUT_DIR = os.environ.get("OUT_DIR", "../out")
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
        out["mask"][b, :n] = 1 if "m" not in s else s["m"]
        if mask_from is not None: out["mask"][b, :mask_from] = 0
        out["vg_init"][b] = s.get("vg_init", s["vg"][0])
    out["vgn"] = (out["vg"] - sc.vg_c) / sc.vg_r; out["vdn"] = out["vd"] / sc.vd_r; out["vg_r"] = np.float32(sc.vg_r); out["vd_s"] = np.float32(getattr(sc, "vd_s", 1.0)); out["ig_over_id"] = np.float32(sc.ig_s / sc.id_s)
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
    def __init__(self, kind="kan", n_states=3, hidden=4, use_res=True, leak_vd=False, spline_reg=None, spline_noise=0.05, veff=False, vd_norm=False, fixed_rates=False, q_knots=1, use_dl=True, fix_alpha=None, reduced=False, tied_g=False, a_init=0.5, sym_share=False, sym_term=False, norm=False):
        super().__init__(); self.norm = norm; self.fixed_rates = fixed_rates; self.tied_g = tied_g; self.sym_share = sym_share or sym_term; self.sym_term = sym_term     # rates independent of V_g and state (linear-circuit prior)
        self.kind, self.ns, self.use_res, self.leak_vd, self.veff = kind, n_states, use_res, leak_vd, veff
        # veff: the ionic networks see only the effective gate-channel voltage V_g - alpha*V_d (Bernards: alpha = 1/2),
        # and the drain-current correction is proportional to V_d. V_d then enters only through physically motivated paths.
        self.alpha = nn.Parameter(torch.tensor(0.5 if fix_alpha is None else float(fix_alpha)))
        self._fix_alpha = fix_alpha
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
            self.cm_a = nn.Parameter(torch.full((n_states,), float(a_init))); self.cm_b = nn.Parameter(torch.zeros(n_states))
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
        elif kind.startswith("bh"):
            # Bernards-consistent hybrid (v4): equilibrium ionic charge Q_eq(u) = A*w*softplus((u-u0)/w) (constant
            # volumetric capacitance above u0, saturating below), shared by the branches in fixed fractions;
            # drain conductance is a function of the stored charge only, G(Q); rates are learned.
            # Q_eq(u) = sum_j a_j w_j softplus(d (u - c_j) / w_j): smooth piecewise-linear charge-voltage curve, linear outside the data
            J = q_knots
            self.q_amp = nn.Parameter(torch.tensor([0.5] + [0.0] * (J - 1))); self.q_u0 = nn.Parameter(torch.linspace(-1.0, 1.0, J) if J > 1 else torch.tensor([-1.0]))
            self.q_lw = nn.Parameter(torch.full((J,), math.log(0.5)))
            self.use_dl = use_dl      # background (double-layer) branch on/off
            self.q_phi = nn.Parameter(torch.zeros(n_states)); self.g2 = nn.Parameter(torch.tensor(0.0))
            # extra branch (last state): background double-layer/geometric charge, linear in u, does not dope the channel
            self.q_lin = nn.Parameter(torch.tensor(0.0)); self.log_kdl = nn.Parameter(torch.tensor(math.log(100.0)))
            if kind == "bh-compact":
                self.cm_c = nn.Parameter(-torch.log(torch.logspace(2, 2 - (n_states - 1), n_states))); self.cm_d = nn.Parameter(torch.zeros(n_states))
            else:
                bnet = (lambda di, do: KAN([di, hidden, do], noise=spline_noise)) if kind == "bh-kan" else (lambda di, do: MLP([di, 16, 16, do]))
                self.f_k = bnet(2, n_states); self.f_G = bnet(1, 1) if use_res else None
        # branch rate constants initialised log-spaced (fast ... slow): 100, 10, 1 1/s
        self.log_kref = nn.Parameter(torch.log(torch.logspace(2, 2 - (n_states - 1), n_states)))
        self.log_C = nn.Parameter(torch.zeros(n_states) - 1.0)
        self.g0 = nn.Parameter(torch.tensor(0.0)); self.g1 = nn.Parameter(torch.zeros(1 if tied_g else n_states))   # tied_g: one conductance slope on the total charge (Bernards)
        self.f_logit = nn.Parameter(torch.tensor(0.0)); self.f_vd = nn.Parameter(torch.tensor(0.0))
        self.leak = nn.Parameter(torch.zeros(4 if leak_vd else 2))   # offset, V_g slope [, V_d slope, V_g*V_d]
        self.res_scale = nn.Parameter(torch.tensor(0.1))
        # recalibration hooks (identity by default): affine on normalised V_g, used for transfer
        self.vg_a = nn.Parameter(torch.tensor(1.0)); self.vg_b = nn.Parameter(torch.tensor(0.0))
        if reduced and kind == "compact":  # remove the exact scale/offset degeneracies of C1: C_i = 1 and b_i = 0
            with torch.no_grad(): self.log_C.zero_(); self.cm_b.zero_()
            self.log_C.requires_grad_(False); self.cm_b.requires_grad_(False)
        if fix_alpha is not None:          # circuit-model variant: alpha = 1/2 (source/drain symmetric by construction) and no V_g remapping
            for p_ in (self.alpha, self.vg_a, self.vg_b): p_.requires_grad_(False)

    def leak_current(self, vgn, vdn):
        l = self.leak[0] + self.leak[1] * vgn
        if self.leak_vd: l = l + self.leak[2] * vdn + self.leak[3] * vgn * vdn
        return l

    def reg_loss(self):
        if self.spline_reg is None or self.kind != "kan": return None
        return sum(m.reg(*self.spline_reg) for m in self.modules() if isinstance(m, KANLayer))

    def physical_params(self):
        p = [self.log_kref, self.log_C, self.g0, self.g1, self.f_logit, self.f_vd, self.leak, self.res_scale, self.vg_a, self.vg_b, self.alpha]
        if self.kind.startswith("bh"): p += [self.q_amp, self.q_u0, self.q_lw, self.q_phi, self.g2, self.q_lin, self.log_kdl]
        return p

    def q_eq(self, u):
        w = self.q_lw.exp(); d = getattr(self, "qdir", 1.0)      # qdir = +1 depletion (charge grows with V_g), -1 accumulation
        return (self.q_amp * w * F.softplus(d * (u.unsqueeze(-1) - self.q_u0) / w)).sum(-1)

    def s_eq(self, vgn, vdn):
        x = torch.stack([vgn, vdn], -1)
        if self.kind in ("kan", "mlp"): return torch.tanh(self.f_eq(x))
        if self.kind == "bernards": return self.eq_lin(x)
        if self.kind.startswith("bh"):
            return torch.cat([self.q_eq(vgn).unsqueeze(-1) * torch.softmax(self.q_phi, 0), (self.q_lin * vgn * float(self.use_dl)).unsqueeze(-1)], -1)
        if self.kind == "compact":
            u = vgn.unsqueeze(-1)
            sig = torch.sigmoid((u - self.cm_v) / self.cm_lw.exp())
            return sig if getattr(self, "norm", False) else self.cm_b + self.cm_a * sig      # norm: state normalised to the branch amplitude
        if self.kind == "diffusion":
            seq = self.dif_a * torch.sigmoid((vgn - self.dif_v0) / self.dif_lw.exp())
            return torch.cat([(self.rc_a * seq).unsqueeze(-1), seq.unsqueeze(-1) * self.dif_w], -1)
        u = vgn                                                     # bisquert-type
        return self.eq_a * F.relu((self.EV - u) / self.lkT.exp()).pow(1.5).unsqueeze(-1).expand(*u.shape, self.ns)

    def rate(self, vgn, vdn, s):
        kref = self.log_kref.exp()
        if self.kind.startswith("bh"):
            kdl = self.log_kdl.exp().expand(*vgn.shape, 1)
            if self.fixed_rates: kd = kref.expand(*vgn.shape, self.ns)
            elif self.kind == "bh-compact": kd = torch.exp(-(self.cm_c + self.cm_d * vgn.unsqueeze(-1)))
            else: kd = kref * F.softplus(self.f_k(torch.stack([vgn, s[..., :self.ns].sum(-1)], -1)) + 0.5413)
            return torch.cat([kd, kdl], -1)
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
        hold_k = self.kind not in ("kan", "mlp", "bh-kan", "bh-mlp") or self.fixed_rates
        k_all = self.rate(vgn, vdn, None) if hold_k else None
        ss = [s]
        for t in range(dt.shape[1]):                                    # only the rate network runs inside the loop
            seq = seq_all[:, t]; k = k_all[:, t] if hold_k else self.rate(vgn[:, t], vdn[:, t], s)
            s = seq + (s - seq) * torch.exp(-k * dt[:, t:t + 1]); ss.append(s)
        S = torch.stack(ss, 1)                                          # [B,T+1,ns]
        C = self.log_C.exp(); f = torch.sigmoid(self.f_logit + self.f_vd * vdn_true)
        if self.sym_share:     # physical drain share = sigmoid(f1 V_D/0.4): 1/2 at V_D = 0 and share(V) + share(-V) = 1 (source/drain symmetric in AC)
            f = torch.sigmoid(self.f_vd * vdn_true) * b.get("ig_over_id", torch.tensor(1.0))
        g1 = self.g1
        if self.kind == "diffusion": C = C[:1].expand(self.ns); g1 = self.g1[:1].expand(self.ns)   # one capacitance, one conductance slope
        if self.kind.startswith("bh"): C = torch.ones(S.shape[-1], device=S.device)
        if getattr(self, "norm", False): C = self.cm_a                   # norm: a_i is the branch charge weight, g1_i the conductance per normalised state
        ich = ((S[:, 1:] - S[:, :-1]) * C).sum(-1) / dt                 # interval-mean charging current (scaled)
        sbar = 0.5 * (S[:, 1:] + S[:, :-1])
        ig = ich + self.leak_current(vgn, vdn_true)
        vdo = vd / b["vd_s"] if self.vd_norm else vd
        if self.kind.startswith("bh"):
            ich = (S[:, 1:] - S[:, :-1]).sum(-1) / dt; ig = ich + self.leak_current(vgn, vdn_true)
            Q = sbar[..., :self.ns].sum(-1); G = self.g0 + self.g1[0] * Q + self.g2 * Q ** 2
            if getattr(self, "f_G", None) is not None: G = G + self.res_scale * self.f_G(Q.unsqueeze(-1)).squeeze(-1)
            idd = vdo * G - f * ich
        elif self.tied_g:
            idd = vdo * (self.g0 + g1[0] * (C * sbar).sum(-1)) - f * (ig if self.sym_term else ich)
        elif self.sym_term:    # the whole gate current (ionic + leakage) leaves through drain and source with the symmetric share
            idd = vdo * (self.g0 + (g1 * sbar).sum(-1)) - f * ig
        else:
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
    "Bernards-hybrid KAN 4b (v4)":     lambda: HybridODE("bh-kan", n_states=4, veff=True, vd_norm=True),
    "Bernards-hybrid MLP 4b (v4)":     lambda: HybridODE("bh-mlp", n_states=4, veff=True, vd_norm=True),
    "Compact Bernards 4b (C2)":        lambda: HybridODE("bh-compact", n_states=4, use_res=False, veff=True, vd_norm=True),
    "Compact Bernards 4b fixed-rate (C2f)": lambda: HybridODE("bh-compact", n_states=4, use_res=False, veff=True, vd_norm=True, fixed_rates=True),
    "Bernards-hybrid KAN 4b fixed-rate (v4f)": lambda: HybridODE("bh-kan", n_states=4, veff=True, vd_norm=True, fixed_rates=True),
    "Compact closed-form sym (C1s)":   lambda: HybridODE("compact", n_states=4, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5),
    "Compact closed-form reduced (C1r)": lambda: HybridODE("compact", n_states=4, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True),
    "Compact tied-G sym (C1t)":        lambda: HybridODE("compact", n_states=4, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, tied_g=True, a_init=0.5 * math.exp(-1)),
    "Compact Bernards sym (C2s)":      lambda: HybridODE("bh-compact", n_states=4, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5),
    "Bernards-hybrid KAN 4b no-DL (v4n)": lambda: HybridODE("bh-kan", n_states=4, veff=True, vd_norm=True, use_dl=False),
    "Compact Bernards 4b no-DL (C2n)": lambda: HybridODE("bh-compact", n_states=4, use_res=False, veff=True, vd_norm=True, use_dl=False),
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





def dc_amp(x, k):
    """Slow part (moving average over one drive period) and 10 Hz amplitude (sqrt(2) x moving RMS of the rest).
    Both are independent of the phase of the drive, which is not stored for the D4 records."""
    ker = torch.ones(1, 1, k, device=x.device, dtype=x.dtype) / k
    mav = lambda y: F.conv1d(F.pad(y.unsqueeze(1), (k // 2, k - 1 - k // 2), mode="replicate"), ker).squeeze(1)
    dc = mav(x); amp = torch.sqrt(2 * mav((x - dc) ** 2) + 1e-12); return dc, amp

def loss_fn(out, b, lam_ig=LAMBDA_IG):
    """Mean over sequences of the variance-normalised MSE (= mean of 1 - R^2 when weights are per sequence)."""
    m = b["mask"]; n = m.sum(1).clamp(min=1)
    if "acamp_n" in b:      # D4: loss on slow currents and on 10 Hz amplitudes only (drive phase unknown)
        k = int(b["acamp_n"]); L = 0.0; parts = []
        for q, lam in (("id", 1.0), ("ig", lam_ig)):
            dt_, at_ = dc_amp(b[q + "_n"], k); dp_, ap_ = dc_amp(out[q], k)
            for tgt, prd in ((dt_, dp_), (at_, ap_)):
                v = (((tgt - (tgt * m).sum() / m.sum()) ** 2) * m).sum() / m.sum()
                l = (((prd - tgt) ** 2) * m).sum() / m.sum() / v.clamp(min=1e-12); L = L + lam * l; parts.append(l.item())
        return L, parts[0], parts[2]
    l_id = ((((out["id"] - b["id_n"]) ** 2) * m).sum(1) / n * b["w_id"]).mean()
    l_ig = ((((out["ig"] - b["ig_n"]) ** 2) * m).sum(1) / n * b["w_ig"]).mean()
    L = l_id + lam_ig * l_ig
    if "ac_n" in b and AC_WEIGHT > 0:      # AC part = signal minus its moving average over one drive period
        k = int(b["ac_n"]); ker = torch.ones(1, 1, k, device=m.device, dtype=m.dtype) / k
        def ac(x): return x - F.conv1d(F.pad(x.unsqueeze(1), (k // 2, k - 1 - k // 2), mode="replicate"), ker).squeeze(1)
        for q, lam in (("id", 1.0), ("ig", lam_ig)):
            e_t, e_p = ac(b[q + "_n"]), ac(out[q]); v = ((e_t ** 2) * m).sum() / m.sum()
            L = L + AC_WEIGHT * lam * (((e_p - e_t) ** 2) * m).sum() / m.sum() / v.clamp(min=1e-12)
    return L, l_id.item(), l_ig.item()

AC_WEIGHT = float(os.environ.get("AC_WEIGHT", "0"))

def train(model, b_train, epochs, lr=3e-3, lam_ig=LAMBDA_IG, params=None, verbose=False, lr_phys=2e-2, tb=None, tr_w=0.0):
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
        if tb is not None and tr_w > 0: L = L + tr_w * transfer_loss(model, tb)
        if not torch.isfinite(L): print("non-finite loss, stopping"); break
        L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        hist.append((L.item(), lid, lig))
        if verbose and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1): print(f"  ep {ep:4d} loss {L.item():.4e} (Id {lid:.3e}, Ig {lig:.3e})")
    if POLISH and getattr(model, "kind", None) in POLISH_KINDS and params is None:
        lp = polish(model, b_train, lam_ig, tb, tr_w, max_iter=int(os.environ.get("POLISH_ITERS", "400")), rounds=int(os.environ.get("POLISH_ROUNDS", "3"))); hist.append((lp, np.nan, np.nan))
    return dict(hist=hist, sec_per_epoch=(time.time() - t0) / max(1, len(hist)))

POLISH = os.environ.get("POLISH", "0") == "1"
POLISH_KINDS = ("compact", "diffusion", "bernards", "bh-compact")
def polish(model, b_train, lam_ig=LAMBDA_IG, tb=None, tr_w=0.0, max_iter=400, rounds=3):
    """L-BFGS (strong Wolfe) in double precision after the Adam phase, on the same loss. Revision-3 protocol for closed-form models."""
    dd = lambda d: {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in d.items()}
    bb = dd(b_train); tbb = None if tb is None else dict(tb, batch=dd(tb["batch"]), target=tb["target"].double())
    model.double(); params = [p for p in model.parameters() if p.requires_grad]
    def full():
        L_ = loss_fn(model(bb), bb, lam_ig)[0]
        if tbb is not None and tr_w > 0: L_ = L_ + tr_w * transfer_loss(model, tbb)
        return L_
    with torch.no_grad(): l0 = float(full())
    for r in range(rounds):
        opt = torch.optim.LBFGS(params, lr=1, max_iter=max_iter, tolerance_grad=1e-10, tolerance_change=1e-13, history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L_ = full()
            if torch.isfinite(L_): L_.backward()
            return L_
        try: opt.step(closure)
        except Exception as e: print("polish error", e); break
        with torch.no_grad(): l1 = float(full())
        if not np.isfinite(l1): break
        if abs(l0 - l1) < 1e-9 * max(abs(l0), 1e-12): break
        l0 = l1
    model.float()
    return l0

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




# ---------------------------------------------------------------- static transfer-curve anchor (v4)
TR_WEIGHT = float(os.environ.get("TR_WEIGHT", "0"))
TR_GRID = np.round(np.arange(0.0, 0.6001, 0.025), 4)        # depletion half of the transfer curve, 0 to 0.6 V

def transfer_targets(fig="Fig S6", grid=TR_GRID, vd_keep=None):
    """Mean of forward and backward sweeps of each static transfer curve, on a common V_g grid.
    Returns list of (vd, grid, id_mean, id_fwd, id_bwd). Fig S6 of the D1 deposit: Vd = +-0.05, +-0.4 V."""
    t = pd.read_parquet(os.path.join(DATA_DIR, "transfer_static.parquet")); t = t[t.source.str.contains(fig, regex=False)]
    out = []
    for src, g in t.groupby("source"):
        vd = float(g.vd.iloc[0])
        if vd_keep is not None and not any(abs(vd - v) < 1e-6 for v in vd_keep): continue
        sw = []
        for _, h in g.groupby("sweep"):
            h = h.groupby("vg", as_index=False).id.mean().sort_values("vg")
            if h.vg.min() > grid.min() + 1e-6 or h.vg.max() < grid.max() - 1e-6: continue
            sw.append(np.interp(grid, h.vg.values, h.id.values))
        if len(sw) == 2: out.append((vd, grid, 0.5 * (sw[0] + sw[1]), sw[0], sw[1]))
    return out

def make_transfer_batch(curves, sc, hold_T=1):
    """Constant-input batch: one row per (curve, V_g). hold_T=1 with the state starting at equilibrium gives the
    steady state of the ODE models exactly; hold_T>1 (log-spaced steps over 5 s) is used for the GRU, whose
    'steady state' is its output at the end of a 5 s hold."""
    vg = np.concatenate([c[1] for c in curves]).astype(np.float32); vd = np.concatenate([np.full(len(c[1]), c[0]) for c in curves]).astype(np.float32)
    B = len(vg); T = hold_T
    dt = np.full((B, T), 1e-3, np.float32) if T == 1 else np.tile(np.diff(np.geomspace(5e-4, 5.0, T + 1)).astype(np.float32), (B, 1))
    b = dict(dt=dt, vg=np.repeat(vg[:, None], T, 1), vd=np.repeat(vd[:, None], T, 1), mask=np.ones((B, T), np.float32))
    b["vgn"] = (b["vg"] - sc.vg_c) / sc.vg_r; b["vdn"] = b["vd"] / sc.vd_r; b["vg_init"] = vg.copy(); b["vg_init_n"] = (vg - sc.vg_c) / sc.vg_r
    b["vg_r"] = np.float32(sc.vg_r); b["vd_s"] = np.float32(getattr(sc, "vd_s", 1.0))
    tgt = np.stack([c[2] for c in curves]) / sc.id_s
    out = {k: torch.tensor(np.asarray(v, np.float32), device=DEVICE) for k, v in b.items()}
    return dict(batch=out, target=torch.tensor(tgt, dtype=torch.float32, device=DEVICE), C=len(curves), G=len(curves[0][1]))

def transfer_pred(model, tb):
    return model(tb["batch"])["id"][:, -1].reshape(tb["C"], tb["G"])

def transfer_loss(model, tb):
    """Shape-only: each curve may differ from the transient device by one scale factor a_c (closed form);
    loss = residual variance / signal variance after that scaling, plus a weak pull of a_c towards 1."""
    p = transfer_pred(model, tb); m = tb["target"]
    a = ((p * m).sum(1) / (m * m).sum(1)).clamp(min=1e-3)
    res = ((p - a[:, None] * m) ** 2).mean(1) / ((a[:, None] * m).var(1, unbiased=False) + 1e-9)
    return res.mean() + 0.1 * (torch.log(a) ** 2).mean()


# ---------------------------------------------------------------- D3: P3HT accumulation-mode OECT (Technion; Zenodo 10987633)
def read_p3ht(f):
    d = pd.read_csv(f, sep="\t", skip_blank_lines=True); d.columns = [c.strip() for c in d.columns]
    d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["Time (s)"])
    return d.rename(columns={"Vgs (V)": "vg", "Ids (A)": "id", "Time (s)": "t", "Vds (V)": "vd", "Igs (A)": "ig"}).reset_index(drop=True)

def p3ht_seq(d, dv_bin=0.01, n_gap=12):
    """Bin samples so each step spans about dv_bin of gate voltage (zero-order hold at the bin's mean V_g);
    targets are bin means. The 15 s hold at 0.1 V (no samples) is split into log-spaced unscored steps."""
    t, vg = d.t.values, d.vg.values; dts = np.median(np.diff(t))
    rate = np.median(np.abs(np.diff(vg)) / np.diff(t)); k = max(1, int(round(dv_bin / (rate * dts))))
    gap = np.flatnonzero(np.diff(t) > 1.0)
    edges = []; a = 0
    for g in list(gap + 1) + [len(t)]:
        e = list(range(a, g, k)) + [g]; edges.append(e); a = g
    rows = []
    for si, e in enumerate(edges):
        if si > 0:     # gap before this segment: hold at the last V_g
            tg0, tg1 = t[e[0] - 1], t[e[0]]; tt = tg0 + (tg1 - tg0) * (np.geomspace(1, 101, n_gap + 1) - 1) / 100
            for j in range(n_gap - 1): rows.append((tt[j], tt[j + 1] - tt[j], vg[e[0] - 1], d.vd.values[e[0] - 1], 0.0, 0.0, 0.0))
            rows.append((tt[n_gap - 1], tt[n_gap] - tt[n_gap - 1], vg[e[0] - 1], d.vd.values[e[0] - 1], d.ig.values[e[0]], d.id.values[e[0]], 0.0))
        for i0, i1 in zip(e[:-1], e[1:]):
            prev = t[i0 - 1] if i0 > 0 and (i0 not in list(gap + 1)) else t[i0] - dts
            rows.append((prev, t[i1 - 1] - prev, vg[i0:i1].mean(), d.vd.values[i0:i1].mean(), d.ig.values[i0:i1].mean(), d.id.values[i0:i1].mean(), 1.0))
    r = np.array(rows)
    return dict(t0=r[:, 0] - r[0, 0], dt=r[:, 1], vg=r[:, 2], vd=r[:, 3], ig=r[:, 4], id=r[:, 5], m=r[:, 6], vg_init=float(vg[0]))

P3 = {}
_p3dir = os.path.join(DATA_DIR, "p3ht")
if os.path.isdir(_p3dir):
    for f in sorted(glob.glob(os.path.join(_p3dir, "*", "0[13] Raw data", "*.txt"))):
        fig = os.path.basename(os.path.dirname(os.path.dirname(f))); sub = os.path.basename(os.path.dirname(f))[:2]
        d = read_p3ht(f); vd = float(np.round(d.vd.mean(), 2))
        rate = float(np.median(np.abs(np.diff(d.vg.values)) / np.diff(d.t.values)))
        grp = {"04 Fig10": "A" if sub == "01" else "B", "05 Fig11": "C", "06 Fig12": "D"}[fig]
        P3[f"D3{grp}_Vd{vd:+.2f}_r{1000 * rate:.0f}"] = p3ht_seq(d)


# ---------------------------------------------------------------- D4: three more polymers from the D2 study (Zenodo 11093664, Figs. S8, S9, S12, S13)
# Processed files: V_GS,DC (slow gate voltage) and the 20 Hz low-passed gate and drain currents at 1 ms; the 10 mV, 10 Hz gate drive
# itself is not stored, so it is re-created with an arbitrary phase and only phase-free quantities are scored.
D4_INFO = {"Fig.S08": ("p(g42T-T)", "p-type accumulation", -1.0), "Fig.S09": ("PEDOT:PSS", "p-type depletion", 1.0),
           "Fig.S12": ("p(gNDI-gT2), p-type regime", "accumulation", -1.0), "Fig.S13": ("p(gNDI-gT2), n-type regime", "accumulation", 1.0)}
def d4_seq(name, bin_s=0.004, v_ac=0.010, f_ac=10.0):
    d = pd.read_parquet(os.path.join(DATA_DIR, "chalmers4", name + ".parquet")); n = len(d); dts = 1e-3
    k = int(round(bin_s / dts)); n = (n // k) * k; t = np.arange(n) * dts
    vd = float(np.nanmedian(d.iddc.values / d.G.values))
    vg = d.vdc.values[:n] + v_ac * np.sin(2 * np.pi * f_ac * t)
    f = lambda x: x[:n].reshape(-1, k).mean(1)
    return dict(t0=t[::k], dt=np.full(n // k, bin_s), vg=f(vg), vd=np.full(n // k, vd), ig=f(d.ig.values), id=f(d.id.values))

for _K in (1, 2, 3, 5):
    MODELS[f"Compact closed-form reduced K{_K} (C1r)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True))
    MODELS[f"Compact closed-form sym K{_K} (C1s)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5))
    MODELS[f"Compact tied-G sym K{_K} (C1t)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, tied_g=True, a_init=0.5 * math.exp(-1)))
for _K in (1, 2, 5):
    MODELS[f"Compact closed-form sym K{_K} symshare (C1s)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, sym_share=True))
for _K in (3, 4):
    MODELS[f"Compact tied-G sym K{_K} symshare (C1t)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, tied_g=True, a_init=0.5 * math.exp(-1), sym_share=True))
    MODELS[f"Compact closed-form reduced K{_K} symshare (C1r)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, sym_share=True))
    MODELS[f"Compact closed-form norm K{_K} symshare (C1n)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, sym_share=True, norm=True))
for _K in (1, 2, 3, 4, 5):
    MODELS[f"Compact closed-form sym K{_K} symterm (C1s)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, sym_term=True))
    MODELS[f"Compact closed-form reduced K{_K} symterm (C1r)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, sym_term=True))
    MODELS[f"Compact tied-G sym K{_K} symterm (C1t)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, tied_g=True, a_init=0.5 * math.exp(-1), sym_term=True))
MODELS["Compact closed-form sym K3 symshare (C1s)"] = lambda: HybridODE("compact", n_states=3, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, sym_share=True)
for _K in (1, 2, 3, 4, 5):   # revision 4: normalised state (exact reparameterisation of C1r: a_i = charge weight, g1_i = conductance per normalised state)
    MODELS[f"Compact closed-form norm K{_K} symshare (C1n)"] = (lambda K=_K: HybridODE("compact", n_states=K, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, sym_share=True, norm=True))
MODELS["Compact tied-G norm K3 symshare (C1tn)"] = lambda: HybridODE("compact", n_states=3, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, tied_g=True, a_init=0.5 * math.exp(-1), sym_share=True, norm=True)
MODELS["Compact closed-form norm K3 symterm (C1n)"] = lambda: HybridODE("compact", n_states=3, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, reduced=True, sym_term=True, norm=True)
MODELS["Compact closed-form sym symshare (C1s)"] = lambda: HybridODE("compact", n_states=4, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, sym_share=True)
MAIN = "HybridODE-KAN (main)"
D1_IDS = sorted([t for t in SEQ if t.startswith("D1_")])


def denorm_state(m):
    """Exact conversion of a normalised-state compact model (C1n / C1tn) into the standard parameterisation (load into the
    matching C1s / C1r / C1t model): s_i = a_i * s_hat_i, so cm_a = a_i, cm_b = 0, log_C = 0, g1_i = h_i / a_i (tied: unchanged)."""
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if not getattr(m, "norm", False): return sd
    if not m.tied_g: sd["g1"] = sd["g1"] / sd["cm_a"]
    sd["cm_b"] = torch.zeros_like(sd["cm_b"]); sd["log_C"] = torch.zeros_like(sd["log_C"])
    return sd
