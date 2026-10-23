# Frozen final model, version 4 (23 Oct 2026; rules below were stated and committed (4fc4987) before any version-4 test run)

Finding that triggered it (training data only): the profile-likelihood refits in an exact reparameterisation of C1r
(normalised states: s_i = a_i * s_hat_i, so a_i is the branch charge weight and h_i = g1_i * a_i the conductance per
normalised state) found a lower optimum of the full-D1 objective: J = 54.42 vs 76.37 (SSR 48.0 vs 66.2). The standard
protocol (600 Adam epochs + L-BFGS polish, default initialisation, seed 0) run in the normalised parameterisation reaches
J = 54.425 directly. The model function is unchanged; only the coordinates the optimiser works in change.

Rules for version 4 (applied unchanged whatever the test results):
1. Parameterisation: "Compact closed-form norm K3 symshare (C1n)" for all compact C1s fits (reduced, 22 parameters),
   converted exactly to the released C1s form for SPICE/Verilog-A (oect_lib.denorm_state). Reason: lower training objective.
2. Leakage path (AC symmetry): fit "Compact closed-form norm K3 symterm (C1n)" (leakage split like the ionic current) on
   all six D1 records + transfer curves with the same protocol. Adopt it if J_symterm <= 1.01 * J_symshare.
3. Output conductance: compute min g_ds of the steady state of the full-D1 fit for V_G in [-0.3, 0.8] V, |V_D| <= 0.4 V.
   If negative, add the penalty lambda * mean(relu(-g_ds)^2) on that grid with the smallest lambda in {0.01, 0.1, 1}
   that gives min g_ds >= 0; adopt it if J rises by at most 1 %; otherwise keep the unpenalised fit and report g_ds < 0.
4. K rule, C1t rule (with "Compact tied-G norm K3 symshare (C1tn)") and item-12 rule: unchanged.
5. Multi-start: 10 starts reported as before; also report the start with the lowest training loss per fold.
6. Baselines C1, C2s, diffusion, Bernards-type: polished protocol (v3), seed 0, so every compact model is fitted to the
   end of L-BFGS.

Outcomes (23 Oct 2026; author's decision after the results: follow rule 1, version 4 is final):
- Rule 1: adopted. Final model = C1n K3 (normalised parameterisation), converted exactly to the released C1s form.
- Rule 2: J_symterm = 119.0 vs J_symshare = 54.4 -> leakage stays at the source (AC asymmetry 6.2% max, 0.47% median).
- Rule 3: min g_ds of the version-4 fit = +0.11 mS (steady state) / +0.45 mS (ngspice, |V_D| <= 0.4 V) -> no penalty needed.
- Rule 4: K rule selects K = 5 (best within-range R2 on both currents: 0.945 / 0.986); K = 5 extrapolates to 0.4 V with
  189% error, so K = 3 is kept as a stated deviation. C1tn fails the C1t rule (D2 10 Hz |I_D| -0.10, D3 rate I_D -0.07,
  D4 10 Hz |I_D| -0.11, |I_G| -0.08). Item 12: the AC loss lowers the 10 Hz |I_G| R2 (0.974 -> 0.840), so it is not kept.
- Rule 5: 10 starts, 0.4 V NRMSE 9.9-13.2%.
- Rule 6: baselines polished (out/rev3_baselines_polished.csv).
- Stages: d1kN, d1TkN, extkN, extTkN, interp_c1nk3T, d2_c1nk3, d2ac_c1nk3, p3rate_c1nk3, p3vd_c1nk3, d4_c1nk3, ms_c1nk3,
  d1vgm_c1nk3, d1vgp_c1nk3, extract_c1nk3, ident3/c1nk3_*; standard-form copies *_c1sk3sN; circuit files *c1sk3sN*.

---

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
