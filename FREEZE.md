# Frozen final model, version 3 (22 Oct 2026; protocol change only, model equations as in version 2)

Why version 3: the fixed-epoch Adam fits of version 2 stopped short of the optimum (D1 objective 88.8 after 600 epochs,
76.3 with L-BFGS). The protocol now ends every closed-form compact fit with an L-BFGS polish. The protocol change was
committed (41ebdbc) before the version-3 runs; the decision to make it was taken after the version-2 results were seen.

- Model: unchanged from version 2 ("Compact closed-form sym K3 symshare (C1s)", 28 trainable / 22 independent parameters).
- Protocol: version-2 Adam schedule unchanged, then L-BFGS (strong Wolfe line search, double precision) on the same loss
  (including the transfer-curve term where used), POLISH=1 in oect_lib.py:
  D1 and D3: up to 3 rounds of 400 iterations (stop when the loss changes by < 1e-9 relative);
  D2 and D4: 1 round of 100 iterations (cost).
- Applied only to the closed-form models (C1s, C1t, K ablation); learned models and earlier baselines keep the Adam-only protocol.
- Decisions under version 3 (rules stated before version 2, applied unchanged):
  - K rule: no K satisfies it (K = 3 misses the best I_G R2 (K = 5, 0.977) by 0.017; K = 4 and K = 5 fail on I_D,
    0.775 and -2.0, through over-fitting the 0.4 V extrapolation). K = 3 is kept; recorded as a deviation from the rule.
  - C1t: fails again (D2 10 Hz |I_D| R2 -0.10 vs 0.74; D4 10 Hz |I_D| -0.11, |I_G| -0.08 relative to C1s).
  - Item 12 (AC loss on D2): passes (10 Hz |I_D| R2 0.74 -> 0.99, |I_G| 0.97 -> 0.98; ngspice peak g_m 0.86x -> 0.94x of
    measured), so the D2 fine-tune uses the AC loss (AC_WEIGHT=1). The no-AC numbers are also reported.
- Stages: interp_c1sk3sPT, d1kP, d1TkP, extkP, extTkP, d2_c1sk3sP, d2ac_c1sk3sP, p3rate_c1sk3sP, p3vd_c1sk3sP,
  d4_c1sk3sP, ms_c1sk3sP, d1vgm_c1sk3sP, d1vgp_c1sk3sP, extract_c1sk3sP; profile likelihood out/ident3/c1sk3sPr_*.

---

# Frozen final model, version 2 (22 Oct 2026; supersedes version 1, commit af3b3ad5)

Why version 2: the AC source/drain symmetry test (item 10, McAndrew 2006) showed that the drain-share term of version 1
broke symmetry outside DC (physical share f*I_D0/I_G0 is not 1/2 at V_D = 0; up to 9% difference in AC admittances).
Version 2 fixes the physical drain share to sigmoid(f1 * V_D / 0.4): 1/2 at V_D = 0 and share(V) + share(-V) = 1.
With it, the K rule (smallest K with within-range R2 of I_D and I_G within 0.01 of the best K; D1, no transfer constraint)
again gives K = 3, and C1t again fails the pre-stated adoption rule (D2 R2 of I_G -0.13, D3 drain-bias R2 of I_G -0.41,
D4 slow I_D -0.07; the rule allowed at most -0.05).

- Model: "Compact closed-form sym K3 symshare (C1s)" in oect_lib.py:
  HybridODE("compact", n_states=3, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5, sym_share=True)
  - s_eq,i = b_i + a_i * sigmoid((u - v_i)/w_i);  1/k_i = exp(c_i + d_i u);  u = (V_G - V_D/2 - v_c)/v_r
  - I_G = I_G0 (sum C_i ds_i/dt + l0 + l1 u)
  - I_D = I_D0 (V_D/V_D0)(g0 + sum g1_i s_i) - share(V_D) * I_G0 sum C_i ds_i/dt,  share = sigmoid(f1 V_D / 0.4)
  - 28 trainable parameters, 22 after removing the two exact degeneracies (C_i = 1, b_i = 0).
- Loss: mean over records of variance-normalised squared error of I_D and I_G (lambda = 1); + transfer-curve shape loss (weight 1) where stated.
- Optimiser: Adam, full batch, cosine schedule, gradient clip 1; lr 1e-2 (closed-form parameters), 2e-2 (g, C, f, leak);
  600 epochs (D1), 400 (D3), 200 (D2, D4). Default initialisation, seed 0.
- Scaling: Scaler() on training records only.
- D1b protocol: unchanged from version 1 (gate channel = channel identical across drain biases that spikes at the edges;
  split (a) train |V_D| = 0.1, 0.3 V, test 0.7, 1.2 V; split (b) D1 fit, two current scales refitted on the split-(a) training records).

Note (after the freeze, recorded for completeness): with the symmetric drain share the AC symmetry error fell from 9.1% to 8.1%
(max) and 1.0% (median); the remainder comes from the gate-leakage path, which this model sends to the source. Sending the
leakage through drain and source with the same symmetric share ("symterm" variant) makes the AC test exact (3e-9) but lowers the
D1 within-range R2 of I_D from 0.944 to 0.882 and raises the 0.4 V NRMSE from 11.2% to 12.8% (K = 3), so the data place the
leakage at the source. Version 2 is kept; the leakage asymmetry is reported as a limitation.
