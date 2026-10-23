# OECT modelling: step 2 fixes (follow-up to results_summary.md)

Run date: 21 Oct 2026. CPU, 3 seeds per configuration, same splits and metrics as the first run. Full tables are in `report.md` and the CSV files.

## What was changed

| Change | Variant name | Idea |
|---|---|---|
| Spline smoothness penalty | 4b smooth | Penalise curvature and size of KAN spline coefficients and start them at zero, so input regions never seen in training fall back to the smooth base function |
| V_d-dependent leakage | 4b leakVd | Steady gate leakage = a + b·V_g + c·V_d + d·V_g·V_d instead of a + b·V_g |
| Effective gate voltage (Bernards) | 4b Veff | The ionic networks see only V_g − α·V_d (α learned, starts at 1/2). The drain-current correction is proportional to V_d |
| Drain-bias normalisation | (v3) | The ohmic term uses V_d divided by the dataset's V_d scale, so the conductance parameters are of order one for any device |
| Veff plus raw V_d | 4b Veff+Vd | As Veff, but the ionic networks also keep V_d as a second input |
| Small-signal loss | AC loss | Extra loss on the 10 Hz part of both currents (signal minus its one-period moving average); used on D2 only |

## Results

### 1. Drain-voltage extrapolation is fixed by the effective-gate-voltage input, not by regularisation

Held-out |V_d| = 0.4 V (training saw only |V_d| ≤ 0.05 V), medians over 2 trajectories × 3 seeds:

| Model | NRMSE I_d (%) | NRMSE I_g (%) | R² I_d | R² I_g |
|---|---|---|---|---|
| KAN 4-branch (before) | 116 | 30.9 | −21.7 | −0.83 |
| KAN 4b smooth (one seed, fold check only) | 260 / 32 (+0.4 V / −0.4 V) | – | – | – |
| **KAN 4b Veff (v3)** | **13.0** | 10.8 | **0.83** | 0.76 |
| KAN 4b Veff+Vd (v3) | 22.8 | 15.5 | 0.48 | 0.50 |
| KAN 4b Veff+leakVd (v2) | 31.4 | 25.6 | −0.03 | −0.52 |
| MLP 4b Veff (v2) | 16.4 | 11.4 | 0.73 | 0.73 |
| MLP 3-branch (before) | 28.2 | 7.4 | 0.21 | 0.88 |
| Bernards-type | 42.2 | 20.8 | −0.95 | 0.02 |
| GRU | 76.2 | 22.8 | −7.3 | −0.08 |

- **The smoothness penalty did not fix the +0.4 V trace.** The KAN failure was not only spline locality. The drain-bias dependence of the ionic charge is unknown outside the training range, and any network that receives V_d as a free input has to guess it.
- **Routing V_d through V_g − α·V_d works.** It reduced the error from 116% to 13%. This is the Bernards picture: the local gate-to-channel voltage falls along the channel. α is learned.
- **The V_d-dependent leakage made extrapolation worse** (I_g R² −0.52 vs 0.76). A linear leakage term extrapolated eight times beyond its fitted range. Drop it.
- **Normalising the ohmic term by the V_d scale (v3)** halved the extrapolation error compared with v2 (13% vs 28%).

### 2. The price is lower charge accuracy within the training range

Within-range folds (|V_d| = 0.01 and 0.05 V held out), means over 4 trajectories × 3 seeds:

| Model | R² I_d | R² I_g | NRMSE I_d (%) | Charge error (%) | I_g t90 error (decades) | Extrapolation NRMSE I_d (%) |
|---|---|---|---|---|---|---|
| KAN 4-branch | **0.964** | **0.989** | **4.97** | **9.8** | **0.032** | 116 |
| KAN 4b Veff+Vd (v3) | 0.960 | 0.985 | 5.26 | 20.8 | 0.102 | 22.8 |
| KAN 4b Veff (v3) | 0.952 | 0.979 | 5.69 | 52.0 | 0.145 | **13.0** |
| GRU | 0.874 | 0.981 | 9.23 | 106 | 0.382 | 76.2 |

- **Charge error rises when the ionic networks lose the raw V_d input.** The 4-branch model's error is 9.8%; Veff's is 52%.
- **The charge check shows why.** In the Veff model the slowest branch takes up slow gate current that the 4-branch model assigned to leakage. At +0.4 V the model charge comes out negative (−279 µC vs +418 µC measured).
- **Veff+Vd sits between the two.**
- **This is a real trade-off, not a tuning issue.** With only six drain biases, the data cannot separate drain-bias effects on the ionic charge from effects on the leakage.
- **All three variants still beat the GRU** on charge (106%) and decay-time error (0.38 decades).

### 3. Gate-voltage extrapolation: improved, still poor

Trained on the 0.3 V step and tested on the 0.5 V step, median NRMSE of I_d:

| Model | NRMSE of I_d |
|---|---|
| KAN Veff (v3) | 36.5% |
| MLP 3-branch | 39.4% |
| Bernards-type | 44.2% |
| KAN 3-branch | 74% |
| GRU | 173% |

No model is usable here. The limit is the data (one gate step size), not the model.

### 4. D2 external test: the drain-bias normalisation plus small-signal loss fixes the transconductance

Mean of 3 seeds, test on cycle 2:

| Model | R² I_d | R² I_g | R² 10 Hz I_d amplitude | R² 10 Hz I_g amplitude | I_g phase error (°) |
|---|---|---|---|---|---|
| 3-branch main, pretrained + full fine-tune (before) | 0.997 | 0.975 | 0.62 ± 0.07 | 0.976 | **3.6** |
| **Veff (v3), pretrained + full fine-tune** | 0.997 | 0.969 | 0.82 ± 0.16 | 0.972 | 7.6 |
| **Veff (v3), pretrained + full fine-tune + AC loss** | 0.996 | 0.967 | **0.989 ± 0.01** | 0.970 | 8.6 |
| Veff (v3), from scratch | 0.971 | 0.975 | −7.1 | 0.972 | 3.3 |
| Veff (v3), from scratch + AC loss | 0.996 | 0.32 | 0.967 | −0.32 | 34 |
| Veff (v3), physical scalars only | 0.60 | 0.12 | 0.41 | −0.60 | 54 |
| GRU from scratch | 0.991 | 0.04 | 0.76 | −1.22 | 26 |

- **The transconductance under-prediction is fixed.** The 10 Hz drain-current amplitude R² went from 0.62 to 0.99 with D1 pretraining, the v3 model and the AC loss, without losing DC or gate-current accuracy.
- **Pretraining is what makes the AC loss safe.** Trained from scratch, the same loss fits the drain current but wrecks the gate current (R² 0.32).
- **Gate-current phase error doubled** (3.6° → 8.6°). It is still far better than the GRU (26°).
- **Refitting only the physical scalars still does not transfer** across the two materials.

**Note.** An earlier v2 run on D2 had a scaling fault: with V_d = 10 mV, the ohmic term needed conductance parameters about 40 times larger than the optimiser could reach, and drain-current R² stayed below 0.4. Those runs are kept under `_superseded/` and are not used. The v3 normalisation was introduced to fix this.

## Recommendation for the paper

- **Report two models, not one:**
  - **KAN 4-branch** for accuracy within the measured range: charge error 9.8%, decay times within 0.03 decades.
  - **KAN 4b Veff (v3)** for use outside it: drain-voltage extrapolation error 13%, and transconductance R² 0.99 on the external device when fine-tuned with the AC loss.
- **Present the trade-off openly** with the Veff+Vd model as the middle point. This is an honest and useful result: where a model gets its drain-bias dependence decides whether it extrapolates.
- **Use the effective-gate-voltage input as the physics-guided contribution.** It is the Bernards picture built into the network inputs, and it is what fixes extrapolation; the KAN-vs-MLP choice matters much less.
- **Drop** the spline smoothness penalty and the V_d-dependent leakage. Report both briefly as tried and not helpful.

## Step 3 (second external device): not done

Your computer has stayed offline, and Zenodo is blocked from my workspace, so the Chalmers supplementary files (Fig. S8, S9, S12, S13 for p(g42T-T), PEDOT:PSS and p(gNDI-gT2); optionally S5 for 5–60 Hz) could not be fetched. Once they are in `F:\oect` (or attached) and the desktop app is connected, the same D2 pipeline runs on them unchanged.
