"""Physical-unit implementation of the final compact model (C1n, normalised states, symmetric drain share) for D5:
time-domain transients (same exponential update as oect_lib) and the exact small-signal (linearised) response.
  u = (V_G - V_D/2 - VGC)/VGR;  s_eq,i = sigmoid((u - v_i)/w_i);  tau_i = exp(c_i + d_i u)
  I_G = IG0 (sum a_i ds_i/dt + l0 + l1 u)
  I_D = ID0 (V_D/VD0)(g0 + sum h_i s_i) - sigmoid(f1 V_D/VDR) IG0 sum a_i ds_i/dt
Small signal around a steady state (s_i = s_eq,i):  ds_i = k_i s_eq,i' du / (k_i + j w),  du = dV_G / VGR."""
import math, numpy as np, torch, torch.nn as nn
torch.set_default_dtype(torch.float64)
VGC, VGR, VD0, VDR, ALPHA = 0.25, 0.25, 0.4, 0.4, 0.5

class C1nPhys(nn.Module):
    def __init__(self, K=3, ID0=1.0, IG0=1.0):
        super().__init__(); self.K = K; self.ID0, self.IG0 = float(ID0), float(IG0)
        self.cm_a = nn.Parameter(torch.full((K,), 0.5)); self.cm_v = nn.Parameter(torch.linspace(-0.3, 0.3, K))
        self.cm_lw = nn.Parameter(torch.full((K,), math.log(0.5))); self.cm_c = nn.Parameter(-torch.log(torch.logspace(2, 2 - (K - 1), K, dtype=torch.float64)))
        self.cm_d = nn.Parameter(torch.zeros(K)); self.g0 = nn.Parameter(torch.tensor(0.0)); self.g1 = nn.Parameter(torch.zeros(K))
        self.f_vd = nn.Parameter(torch.tensor(0.0)); self.leak = nn.Parameter(torch.zeros(2))
    @classmethod
    def from_oect(cls, m, sc, id_scale=1.0, ig_scale=1.0):
        """copy a fitted oect_lib C1n model (normalised coordinates) and its Scaler; scale ID0, IG0 for another geometry"""
        p = cls(K=m.ns, ID0=sc.id_s * id_scale, IG0=sc.ig_s * ig_scale)
        with torch.no_grad():
            for k in ("cm_a", "cm_v", "cm_lw", "cm_c", "cm_d", "g0", "g1", "f_vd", "leak"): getattr(p, k).copy_(getattr(m, k).detach().double())
        assert abs(sc.vg_c - VGC) < 1e-9 and abs(sc.vg_r - VGR) < 1e-9 and abs(sc.vd_r - VDR) < 1e-9 and abs(sc.vd_s - VD0) < 1e-6
        return p
    def u(self, vg, vd): return (vg - ALPHA * vd - VGC) / VGR
    def seq(self, u): return torch.sigmoid((u.unsqueeze(-1) - self.cm_v) / self.cm_lw.exp())
    def rate(self, u): return torch.exp(-(self.cm_c + self.cm_d * u.unsqueeze(-1)))
    def share(self, vd): return torch.sigmoid(self.f_vd * vd / VDR)
    def transient(self, dt, vg, vd, vg_init):
        """dt, vg, vd: [T] tensors (vg[t] applied over the interval of length dt[t] ending at sample t); returns I_D, I_G [T] in A"""
        u = self.u(vg, vd); se = self.seq(u); k = self.rate(u)
        s = self.seq(self.u(torch.as_tensor(vg_init, dtype=vg.dtype), vd[0])); S = [s]
        for t in range(len(dt)):
            s = se[t] + (s - se[t]) * torch.exp(-k[t] * dt[t]); S.append(s)
        S = torch.stack(S); ich = ((S[1:] - S[:-1]) * self.cm_a).sum(-1) / dt; sbar = 0.5 * (S[1:] + S[:-1])
        ig = self.IG0 * (ich + self.leak[0] + self.leak[1] * u)
        idd = self.ID0 * (vd / VD0) * (self.g0 + (self.g1 * sbar).sum(-1)) - self.share(vd) * self.IG0 * ich
        return idd, ig
    def steady(self, vg, vd):
        u = self.u(vg, vd); s = self.seq(u)
        return self.ID0 * (vd / VD0) * (self.g0 + (self.g1 * s).sum(-1)), self.IG0 * (self.leak[0] + self.leak[1] * u)
    def small_signal(self, vg, vd, f, vac=1.0, quasi_static=False):
        """complex drain and gate current amplitudes (A) for a gate sine of amplitude vac (V) at frequencies f (Hz)"""
        vg = torch.as_tensor(vg, dtype=torch.float64); vd = torch.as_tensor(vd, dtype=torch.float64)
        u = self.u(vg, vd); z = (u - self.cm_v) / self.cm_lw.exp(); sg = torch.sigmoid(z); dse = sg * (1 - sg) / self.cm_lw.exp()
        k = torch.exp(-(self.cm_c + self.cm_d * u)); w = 2 * math.pi * torch.as_tensor(f, dtype=torch.float64).unsqueeze(-1)
        du = vac / VGR
        ds = (k * dse * du) / (k + 1j * w) if not quasi_static else (dse * du) * torch.ones_like(w)
        ich = (1j * w * ds * self.cm_a).sum(-1)
        ig = self.IG0 * (ich + self.leak[1] * du)
        idd = self.ID0 * (vd / VD0) * (self.g1 * ds).sum(-1) - self.share(vd) * self.IG0 * ich
        return idd, ig
