# OECT modelling: results of the first full run

Run date: 21 Oct 2026. CPU only, 3 seeds, 600 training epochs on D1 and 200 on D2/S6. Full tables are in `report.md`, per-trajectory numbers in the CSV files, plots in `figs/`.

## Setup in one paragraph

D1 has six PEDOT:PSS gate-step transients (Bisquert lab), one per drain bias (±0.01, ±0.05, ±0.4 V). Each run trained on four of them and tested on both polarities of the held-out |V_d|.
- Holding out |V_d| = 0.01 or 0.05 V tests within the training range.
- Holding out |V_d| = 0.4 V tests extrapolation: the model has then only seen |V_d| ≤ 0.05 V. Results are reported separately for this case, because it dominates any mean.

D2 (Chalmers, a different material and an accumulation-mode device, with a slow sweep plus a 10 Hz sine) was used for the external test. All models predict from the applied voltages only; no measured current is fed back.

## Main findings

**1. The 4-branch hybrid model is the best model within the training range.** Within-range folds, mean over 4 trajectories × 3 seeds:

| Model | R² I_d | R² I_g | NRMSE I_d (%) | NRMSE I_g (%) | Charge error (%) | I_g t90 error (decades) |
|---|---|---|---|---|---|---|
| Hybrid ODE, KAN, 4 branches | **0.964** | **0.989** | **4.97** | **2.58** | **9.8** | **0.032** |
| Hybrid ODE, MLP, 3 branches | 0.959 | 0.981 | 5.30 | 3.33 | 29.1 | 0.172 |
| Hybrid ODE, KAN, 3 branches (planned main) | 0.893 | 0.983 | 7.74 | 3.23 | 17.4 | 0.062 |
| GRU | 0.874 | 0.981 | 9.23 | 3.47 | 106 | 0.382 |
| Latent ODE (no physical readout) | 0.897 | 0.944 | 8.50 | 6.01 | 47.4 | 0.193 |
| Bounded KAN-GRU | 0.531 | 0.976 | 16.7 | 3.96 | 48.1 | 0.192 |
| Bernards-type | 0.644 | 0.832 | 15.2 | 10.4 | 52.6 | 0.157 |
| Bisquert-type | 0.213 | 0.839 | 22.5 | 10.2 | 62.9 | 0.290 |
| Static MLP | 0.280 | 0.058 | 21.9 | 25.0 | 100 | – |

**2. The new metrics separate models that R² cannot.**
- The GRU matches the hybrid models on R² of gate current (0.981).
- But its transient charge is off by 106% and its 90% decay time by 0.38 decades (a factor of 2.4).
- The hybrid models conserve charge by construction, and it shows: 9.8% charge error for the 4-branch model.
- Against the GRU, the 4-branch model is better on charge error on 4/4 within-range trajectories (paired t p < 0.001) and on all six trajectories (Wilcoxon and sign test p = 0.031, the smallest possible with n = 6).
- On R² and NRMSE of drain current the advantage over the GRU is small: 4/4 trajectories, but p ≈ 0.04–0.06.

**3. Ablations.** Every row below is checked against the 3-branch KAN model.
- **One branch instead of three:** clearly worse (R² of I_d 0.54 vs 0.89). The gate current decays over about three decades of time, and a single time constant cannot follow it.
- **Four branches instead of three:** better on every within-range metric (4/4 trajectories). The fourth branch settles at a time constant of about 3–5 s. With it, the model's charge matches the integral of measured gate current within 1–4% for |V_d| ≤ 0.05 V; the 3-branch model was off by about 20%.
- **No gate-current loss:** drain current still fits (R² 0.90), but gate current fails (R² −0.05). Training on I_g is what makes the state physical.
- **No KAN residual on the drain current:** similar accuracy (R² 0.94).
- **MLP instead of KAN:** similar pointwise accuracy, 4× faster per epoch, but worse charge and decay-time errors.

**4. Drain-voltage extrapolation (held-out |V_d| = 0.4 V) breaks the KAN models.**
- Median NRMSE of I_d:
  - MLP hybrid 28%, Bernards 42%, KAN no-residual 59%, GRU 76%
  - KAN 4-branch 116%, KAN 3-branch 138%, bounded KAN-GRU 229%
- Likely cause: B-spline edges are local. Spline coefficients in input regions the training data never reached keep their random initial values, so a KAN does not extrapolate. An MLP's smooth activations degrade more gently.
- This needs either training data that covers the operating range, or a KAN with a regularised or linear extension outside the grid.

**5. Gate-voltage extrapolation fails for every model.** Trained on the 0.3 V step only and tested on the 0.5 V step:
- Median NRMSE of I_d is 39% (MLP hybrid) to 173% (GRU).
- D1 contains only one gate step size, so no model can learn the voltage dependence of the equilibrium charge from it.
- This limits the paper more than the model choice does.

**6. External test on D2 (Chalmers).** Mean of 3 seeds, test on cycle 2:

| Model | R² I_d | R² I_g | R² 10 Hz I_d amplitude | R² 10 Hz I_g amplitude | I_g phase error (°) |
|---|---|---|---|---|---|
| D1-pretrained, full fine-tune (L2) | **0.997** | **0.976** | 0.62 | **0.976** | **3.6** |
| Same model from scratch (L3) | 0.966 | 0.972 | −8.6 | 0.969 | 4.9 |
| GRU from scratch | 0.991 | 0.04 | **0.76** | −1.22 | 26 |
| Bernards-type | 0.02 | 0.55 | −8.5 | −0.01 | 6.8 |
| D1 model, physical scalars only (L1) | −0.03 | 0.13 | −0.10 | −0.42 | 69 |

- **Pretraining on D1 helps.** It raises drain-current R² from 0.966 to 0.997, and removes a large overestimate of the 10 Hz transconductance: R² goes from −8.6 to 0.62.
- **Refitting only the physical scalars does not transfer.** The learned shapes from a depletion-mode PEDOT:PSS device do not carry over to an accumulation-mode polymer.
- **The GRU fits the slow drain current but not the gate current.**
- **No model gets the small-signal transconductance fully right.** All models under-predict its peak (measured about 600 nA; best model about 300 nA).

**7. Controls.** For the main model with the inputs shuffled in time, median R² of I_d drops from 0.90 to −2.5; with them reversed, to −1.3. The models use the input history.

**8. Interpretation** (4-branch model trained on all six D1 trajectories, 3 seeds):
- **Time constants:** the branches settle near 5–10 ms, 200–300 ms, 300–500 ms and 2–6 s, consistently across seeds.
- **Ionic current reaching the drain:** the fraction f is 0.083–0.085 at V_d = 0 in all three seeds.
- **Equilibrium charge:** rises with V_g, as cation uptake in PEDOT:PSS should. The curve shifts with V_d, which fits a gate-to-channel voltage that falls along the channel.
- **Charge check failure at |V_d| = 0.4 V:** the check fails there, worst at +0.4 V, where the measured gate current drops below the fitted leakage. A single leakage term linear in V_g is too simple.

## What this means for the paper

- **Main model:** make the 4-branch hybrid ODE the main model. The 3-branch KAN version becomes an ablation.
- **Headline claim:** lead with charge conservation and decay-time accuracy, not R². That is where the hybrid models beat the GRU clearly; on R² the gap is small.
- **Limitations to report up front:**
  - KAN fails at drain-voltage extrapolation.
  - Every model fails at gate-voltage extrapolation; D1 has a single gate step.
  - The within-range statistics rest on n = 4 trajectories from one device.
- **Data to look for:** a dataset with several gate-step sizes. The Bisquert group may have it; it is worth an email.
- **D1b Fig. S6 (second device):** results are mixed (median drain-current NRMSE 32% for the from-scratch model, 38% after fine-tuning). The inferred channel assignment makes them unreliable. Leave this set out of the paper unless the authors confirm the channel order.

## Checks still needed

- The level of V_g before t = 0 in D1 (assumed 0 V).
- The leakage model for |V_d| = 0.4 V.
- Whether a smoothness penalty or a wider spline grid fixes KAN extrapolation in V_d.
