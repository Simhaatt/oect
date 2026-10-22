"""Shared helpers for the 2026-10 revision experiments (multi-start, profile likelihood, physical units, gate-level robustness)."""
import os, math, pickle, numpy as np, torch
import oect_lib as L

def random_init(m, seed):
    """Random start for a closed-form compact model (start 0 = the default initialisation)."""
    if seed == 0: return m
    g = torch.Generator().manual_seed(1000 + seed); K = m.ns
    U = lambda lo, hi, n=K: lo + (hi - lo) * torch.rand(n, generator=g)
    with torch.no_grad():
        m.cm_v.copy_(torch.sort(U(-0.9, 0.9))[0])                       # sigmoid midpoints (normalised V)
        m.cm_lw.copy_(torch.log(U(0.15, 1.0)))                           # sigmoid widths
        m.cm_c.copy_(torch.sort(torch.log(10 ** U(-3.0, 1.0)))[0])       # ln tau at u = 0, from 1 ms to 10 s, fast to slow
        m.cm_d.copy_(0.5 * torch.randn(K, generator=g))
        amp = (0.5 * math.exp(-1)) if not m.cm_b.requires_grad else 0.5
        m.cm_a.copy_(amp * U(0.3, 1.7) * torch.where(torch.rand(K, generator=g) < 0.5, -1.0, 1.0))
        if m.log_C.requires_grad: m.log_C.copy_(U(-2.0, 0.0))
        m.g0.copy_(0.2 * torch.randn((), generator=g)); m.g1.copy_(0.2 * torch.randn(m.g1.shape, generator=g))
        m.f_logit.copy_(-1.0 + torch.randn((), generator=g)); m.f_vd.copy_(0.5 * torch.randn((), generator=g))
    return m

def record(store, key, m, b, sc, seqs, names, extra=None):
    pid, pig = L.predict(m, b, sc)
    for i, (s, nm) in enumerate(zip(seqs, names)):
        n = len(s["dt"]); msk = b["mask"][i].cpu().numpy()[:n] > 0
        store[key + (nm,)] = dict(t0=s["t0"], dt=s["dt"], vg=s["vg"], vd=s["vd"], id=s["id"], ig=s["ig"],
                                  pid=pid[i][:n], pig=pig[i][:n], mask=msk, **(extra or {}))

def n_free(m):
    """parameters that receive a gradient from the D1 loss (log_kref and res_scale are unused by the compact models)"""
    skip = {"log_kref", "res_scale"}
    return sum(p.numel() for k, p in m.named_parameters() if p.requires_grad and k not in skip)
