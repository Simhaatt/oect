# Frozen final model (written before the D1b test, item 7)

- Model: "Compact closed-form sym K3 (C1s)" in oect_lib.py: HybridODE("compact", n_states=3, use_res=False, veff=True, vd_norm=True, fix_alpha=0.5)
  - s_eq,i = b_i + a_i * sigmoid((u - v_i)/w_i);  1/k_i = exp(c_i + d_i u);  u = (V_G - V_D/2 - v_c)/v_r
  - I_G = I_G0 (sum C_i ds_i/dt + l0 + l1 u);  I_D = I_D0 [(V_D/V_D0)(g0 + sum g1_i s_i) - f(V_D) sum C_i ds_i/dt],  f = sigmoid(f0 + f1 V_D/0.4)
  - K = 3 chosen by the pre-stated rule (smallest K with within-range R2 of I_D and I_G within 0.01 of the best K; D1, no transfer constraint).
  - Tied-conductance variant C1t not adopted (within-range R2 of I_D 0.780 vs 0.916; rule required within 0.02).
- Loss: mean over records of variance-normalised squared error of I_D and I_G (lambda = 1); + transfer-curve shape loss (weight 1) where stated.
- Optimiser: Adam, full batch, cosine schedule, gradient clip 1; lr 1e-2 (cm_* params), 2e-2 (g, C, f, leak); 600 epochs (D1-type data).
- Initialisation: defaults in HybridODE (deterministic; seed 0).
- Scaling: Scaler() on training records (current scales = max |I| in training; V_G mapped to [-1, 1] over the applied range).
- D1b protocol (decided before opening D1b): gate channel = the channel identical across drain biases that spikes at the gate edges;
  split (a): train on the two smallest |V_D| (both polarities), test on the rest; split (b): D1 fit (all six records + transfer shape),
  refit only the two current scales (one least-squares factor for I_G and one for I_D, fitted on the split-(a) training records),
  keep every other D1 parameter and the D1 voltage scaling, and predict the split-(a) test records. Metrics: R2 and NRMSE of I_D and I_G per record,
  medians over the test records; charge per pulse.
