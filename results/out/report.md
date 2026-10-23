# OECT modelling results

Output folder: `out`. All p-values two-sided. Metrics computed on log-spaced interval grids (bin-averaged currents).


## D1 leave-one-|V_d|-out

Seeds: [0, 1, 2]. Three folds; each holds out both polarities of one |V_d|.
The |V_d| = 0.4 V fold is extrapolation: training then covers only |V_d| ≤ 0.05 V. It is reported separately, because it dominates any mean.

### Within-range folds (held-out |V_d| = 0.01 and 0.05 V; 4 trajectories × seeds), means. Rows sorted by R² of I_d

Metric meanings:
- R2 / R2_timew: coefficient of determination, unweighted on the log grid (emphasises transients) or weighted by interval duration (emphasises steady state).
- NRMSE_pct: RMSE as % of the measured range of that trajectory. MAE_A: mean absolute error in amperes.
- peak_ig_err_pct: error of the first gate-current interval after each step (% of measured).
- charge_err_pct: error of the transient charge ∫(I_g − I_g,final)dt per step (%).
- ig_t50/t90_err_dec: error of the time for the gate current to complete 50/90% of its decay, in decades (|log10 ratio|).
- id_settle_err_pct: error of the settled drain current, % of the measured drain-current change. id_t50_err_dec: drain-current half-change time error (decades). Both only where the change exceeds 5% of the final value.

| model                             |   R2_id |    R2_ig |   R2_timew_id |   NRMSE_pct_id |   NRMSE_pct_ig |   MAE_A_id |   MAE_A_ig |   peak_ig_err_pct |   charge_err_pct |   ig_t50_err_dec |   ig_t90_err_dec |   id_settle_err_pct |   id_t50_err_dec |   params |   sec_per_epoch |   R2_id_sd |   R2_ig_sd |
|:----------------------------------|--------:|---------:|--------------:|---------------:|---------------:|-----------:|-----------:|------------------:|-----------------:|-----------------:|-----------------:|--------------------:|-----------------:|---------:|----------------:|-----------:|-----------:|
| HybridODE-KAN 4-branch (var.)     |  0.9644 |  0.9886  |        0.8975 |          4.973 |          2.576 |  1.667e-05 |  1.151e-05 |             5.808 |             9.79 |          0.08586 |          0.03162 |              11.86  |           0.1441 |      596 |        0.3994   |    0.01708 |   0.006963 |
| HybridODE-KAN 4b Veff+Vd (v3)     |  0.9596 |  0.9847  |        0.7875 |          5.257 |          3.002 |  1.62e-05  |  1.368e-05 |             7.391 |            20.78 |          0.09483 |          0.1017  |              10.58  |           0.1184 |      597 |        0.4005   |    0.02475 |   0.009479 |
| HybridODE-MLP (abl.)              |  0.9592 |  0.9812  |        0.9293 |          5.296 |          3.328 |  1.693e-05 |  1.51e-05  |            10.47  |            29.14 |          0.1742  |          0.1718  |              11.44  |           0.2424 |     1112 |        0.08358  |    0.02216 |   0.0144   |
| HybridODE-KAN 4b Veff+leakVd (v2) |  0.9562 |  0.9826  |        0.9354 |          5.492 |          3.225 |  1.742e-05 |  1.507e-05 |             7.643 |            53.57 |          0.1843  |          0.1568  |               5.239 |           0.1732 |      599 |        0.4224   |    0.01588 |   0.01338  |
| HybridODE-KAN 4b Veff (v2)        |  0.9533 |  0.9768  |        0.8506 |          5.655 |          3.78  |  1.813e-05 |  1.727e-05 |            10.27  |            44.75 |          0.1929  |          0.1552  |               5.866 |           0.1831 |      597 |        0.4234   |    0.01505 |   0.0136   |
| HybridODE-KAN 4b Veff (v3)        |  0.9522 |  0.9794  |        0.9424 |          5.69  |          3.554 |  1.778e-05 |  1.589e-05 |             9.665 |            52.02 |          0.1773  |          0.1452  |               5.311 |           0.1703 |      597 |        0.3889   |    0.02251 |   0.01289  |
| HybridODE-KAN no-res (abl.)       |  0.9422 |  0.9798  |        0.7428 |          6.108 |          3.385 |  1.847e-05 |  1.625e-05 |             7.969 |            19.79 |          0.1221  |          0.08843 |              13.14  |           0.1773 |      413 |        0.3327   |    0.05504 |   0.0175   |
| HybridODE-MLP 4b Veff (v2)        |  0.9414 |  0.9745  |        0.7978 |          6.22  |          3.844 |  1.879e-05 |  1.885e-05 |             6.17  |            33.68 |          0.09482 |          0.1535  |              10.95  |           0.1407 |     1150 |        0.0922   |    0.03933 |   0.01809  |
| Compact closed-form 4b Veff (C1)  |  0.9103 |  0.9667  |        0.7137 |          7.646 |          4.37  |  2.2e-05   |  1.946e-05 |             8.618 |            20.86 |          0.1652  |          0.1151  |               6.667 |           0.1658 |       45 |        0.02596  |    0.05873 |   0.02301  |
| Diffusion-type (B7)               |  0.906  |  0.9189  |        0.7866 |          7.942 |          6.881 |  2.195e-05 |  3.093e-05 |            11.87  |            53.83 |          0.3366  |          0.2102  |              14.85  |           0.3491 |       43 |        0.02979  |    0.04509 |   0.05189  |
| HybridODE-KAN no-Ig loss (abl.)   |  0.9006 | -0.05213 |        0.7869 |          8.16  |         26.29  |  2.551e-05 |  0.0001205 |            79.43  |            69.24 |          0.5344  |          0.3172  |              10.18  |           0.3323 |      521 |        0.3573   |    0.0618  |   0.2478   |
| Latent ODE (B6)                   |  0.8966 |  0.9442  |        0.7773 |          8.5   |          6.012 |  2.526e-05 |  2.936e-05 |            22.98  |            47.44 |          0.4225  |          0.1934  |               8.52  |           0.2404 |      878 |        0.1167   |    0.05802 |   0.01469  |
| HybridODE-KAN (main)              |  0.8926 |  0.9827  |        0.633  |          7.74  |          3.228 |  2.487e-05 |  1.48e-05  |             8.312 |            17.36 |          0.1296  |          0.06174 |              11.76  |           0.1335 |      521 |        0.3484   |    0.1238  |   0.01083  |
| GRU (B4)                          |  0.8743 |  0.9814  |        0.8976 |          9.233 |          3.474 |  3.158e-05 |  1.712e-05 |             4.567 |           106.3  |          0.09481 |          0.382   |               7.416 |           0.6278 |     7874 |        0.03776  |    0.08532 |   0.005409 |
| Bernards-type (B1)                |  0.6436 |  0.8322  |        0.1484 |         15.22  |         10.45  |  4.781e-05 |  4.509e-05 |            43.8   |            52.63 |          0.6922  |          0.1567  |              20.43  |           0.6598 |       14 |        0.01819  |    0.3689  |   0.0367   |
| HybridODE-KAN 1-branch (abl.)     |  0.5402 |  0.9031  |       -0.8402 |         17.2   |          7.929 |  5.305e-05 |  3.364e-05 |            36.75  |            37.31 |          0.7122  |          0.1167  |              18.41  |           0.5637 |      371 |        0.3271   |    0.2676  |   0.02941  |
| Bounded KAN-GRU (B5)              |  0.5313 |  0.9756  |       -0.4547 |         16.69  |          3.956 |  4.934e-05 |  2.042e-05 |            10.3   |            48.13 |          0.1971  |          0.1919  |              16.78  |           0.605  |     8674 |        0.4166   |    0.6317  |   0.008379 |
| Static MLP (B3)                   |  0.2799 |  0.05846 |       -3.704  |         21.85  |         24.96  |  7.607e-05 |  0.0001285 |            70.02  |           100    |        nan       |        nan       |              40.44  |         nan      |     4482 |        0.002276 |    0.2421  |   0.01727  |
| Bisquert-type (B2)                |  0.2129 |  0.8389  |       -1.181  |         22.46  |         10.21  |  6.786e-05 |  4.47e-05  |            42.29  |            62.92 |          0.5581  |          0.2901  |              31.89  |           0.5257 |       14 |        0.01952  |    0.7075  |   0.04417  |


### Extrapolation fold (held-out |V_d| = 0.4 V; 2 trajectories × seeds), medians. Sorted by NRMSE of I_d

| model                             |     R2_id |    R2_ig |   NRMSE_pct_id |   NRMSE_pct_ig |   charge_err_pct |   ig_t50_err_dec |
|:----------------------------------|----------:|---------:|---------------:|---------------:|-----------------:|-----------------:|
| HybridODE-KAN 4b Veff (v3)        |   0.8271  |  0.7587  |          12.96 |         10.8   |            38.42 |           0.3244 |
| HybridODE-MLP 4b Veff (v2)        |   0.7324  |  0.7313  |          16.37 |         11.45  |            54.72 |           0.4434 |
| Compact closed-form 4b Veff (C1)  |   0.6726  |  0.5887  |          17.01 |         14.07  |            74.24 |           0.351  |
| HybridODE-KAN 4b Veff+Vd (v3)     |   0.4791  |  0.5018  |          22.85 |         15.5   |            43.81 |           0.5453 |
| HybridODE-KAN 4b Veff (v2)        |  -0.02913 |  0.776   |          28.12 |         10.45  |            61.32 |           0.4193 |
| HybridODE-MLP (abl.)              |   0.2071  |  0.8764  |          28.19 |          7.433 |            65.24 |           0.4762 |
| HybridODE-KAN 4b Veff+leakVd (v2) |  -0.03066 | -0.5152  |          31.45 |         25.6   |            91.26 |           0.4797 |
| Static MLP (B3)                   |  -0.425   |  0.02848 |          35.97 |         21.74  |           100    |         nan      |
| Diffusion-type (B7)               |  -0.9742  |  0.6443  |          38.94 |         12.61  |            94.06 |           0.5191 |
| Bernards-type (B1)                |  -0.9461  |  0.01803 |          42.21 |         20.76  |            67.1  |           0.7502 |
| HybridODE-KAN no-res (abl.)       |  -3.19    |  0.01235 |          59.33 |         22.96  |            67.34 |           0.5357 |
| Bisquert-type (B2)                |  -5.82    |  0.04372 |          72.1  |         20.54  |            63.53 |           0.6311 |
| GRU (B4)                          |  -7.283   | -0.07664 |          76.22 |         22.79  |           155.1  |           0.9538 |
| Latent ODE (B6)                   | -18.34    | -2.609   |         110    |         40.67  |            46.75 |           0.9156 |
| HybridODE-KAN 4-branch (var.)     | -21.74    | -0.8293  |         115.7  |         30.9   |            43.57 |           0.5917 |
| HybridODE-KAN (main)              | -30.9     | -0.1555  |         138.4  |         23.52  |            28.26 |           0.399  |
| HybridODE-KAN no-Ig loss (abl.)   | -34.25    | -2.389   |         147.3  |         40.55  |           267.6  |           0.777  |
| HybridODE-KAN 1-branch (abl.)     | -61.83    | -1.734   |         192.1  |         36.86  |            55.23 |           0.3477 |
| Bounded KAN-GRU (B5)              | -84.77    |  0.4244  |         229    |         16.68  |           129.3  |           0.5558 |


### Median R² and NRMSE by held-out |V_d|

| model                             |   NRMSE_pct_id |Vd|=0.01 |   NRMSE_pct_id |Vd|=0.05 |   NRMSE_pct_id |Vd|=0.4 |   NRMSE_pct_ig |Vd|=0.01 |   NRMSE_pct_ig |Vd|=0.05 |   NRMSE_pct_ig |Vd|=0.4 |   R2_id |Vd|=0.01 |   R2_id |Vd|=0.05 |   R2_id |Vd|=0.4 |   R2_ig |Vd|=0.01 |   R2_ig |Vd|=0.05 |   R2_ig |Vd|=0.4 |
|:----------------------------------|-------------------------:|-------------------------:|------------------------:|-------------------------:|-------------------------:|------------------------:|------------------:|------------------:|-----------------:|------------------:|------------------:|-----------------:|
| Bernards-type (B1)                |                    10.3  |                    19.3  |                    42.2 |                    10.4  |                    10.6  |                   20.8  |            0.821  |             0.555 |          -0.946  |            0.839  |            0.827  |           0.018  |
| Bisquert-type (B2)                |                    14.1  |                    30.8  |                    72.1 |                     9.61 |                    10.8  |                   20.5  |            0.609  |            -0.184 |          -5.82   |            0.859  |            0.818  |           0.0437 |
| Bounded KAN-GRU (B5)              |                    14    |                    15.2  |                   229   |                     4.07 |                     4.19 |                   16.7  |            0.669  |             0.725 |         -84.8    |            0.976  |            0.976  |           0.424  |
| Compact closed-form 4b Veff (C1)  |                     7.24 |                     8.05 |                    17   |                     5.91 |                     2.83 |                   14.1  |            0.912  |             0.909 |           0.673  |            0.946  |            0.987  |           0.589  |
| Diffusion-type (B7)               |                     8.03 |                     7.86 |                    38.9 |                     9.13 |                     4.63 |                   12.6  |            0.891  |             0.921 |          -0.974  |            0.873  |            0.965  |           0.644  |
| GRU (B4)                          |                     6.38 |                    11.3  |                    76.2 |                     3.42 |                     3.26 |                   22.8  |            0.929  |             0.86  |          -7.28   |            0.982  |            0.984  |          -0.0766 |
| HybridODE-KAN (main)              |                     6.25 |                     7.37 |                   138   |                     2.62 |                     3.49 |                   23.5  |            0.934  |             0.935 |         -30.9    |            0.989  |            0.98   |          -0.156  |
| HybridODE-KAN 1-branch (abl.)     |                    19.1  |                    15    |                   192   |                     7.35 |                     7.87 |                   36.9  |            0.407  |             0.731 |         -61.8    |            0.915  |            0.906  |          -1.73   |
| HybridODE-KAN 4-branch (var.)     |                     3.9  |                     5.12 |                   116   |                     2.49 |                     3.13 |                   30.9  |            0.974  |             0.969 |         -21.7    |            0.99   |            0.985  |          -0.829  |
| HybridODE-KAN 4b Veff (v2)        |                     5.83 |                     5.45 |                    28.1 |                     3.66 |                     3.61 |                   10.5  |            0.94   |             0.965 |          -0.0291 |            0.979  |            0.98   |           0.776  |
| HybridODE-KAN 4b Veff (v3)        |                     5.47 |                     5.4  |                    13   |                     3.36 |                     3.77 |                   10.8  |            0.952  |             0.965 |           0.827  |            0.983  |            0.978  |           0.759  |
| HybridODE-KAN 4b Veff+Vd (v3)     |                     4.27 |                     5.74 |                    22.8 |                     2.58 |                     3.47 |                   15.5  |            0.969  |             0.961 |           0.479  |            0.99   |            0.982  |           0.502  |
| HybridODE-KAN 4b Veff+leakVd (v2) |                     5.68 |                     5.42 |                    31.4 |                     2.93 |                     3.3  |                   25.6  |            0.948  |             0.965 |          -0.0307 |            0.987  |            0.983  |          -0.515  |
| HybridODE-KAN no-Ig loss (abl.)   |                     6    |                     8.56 |                   147   |                    25.6  |                    24.7  |                   40.6  |            0.937  |             0.912 |         -34.3    |           -0.0297 |            0.0807 |          -2.39   |
| HybridODE-KAN no-res (abl.)       |                     4.73 |                     6.45 |                    59.3 |                     2.78 |                     4.46 |                   23    |            0.962  |             0.951 |          -3.19   |            0.988  |            0.972  |           0.0123 |
| HybridODE-MLP (abl.)              |                     4.33 |                     5.6  |                    28.2 |                     3.31 |                     2.8  |                    7.43 |            0.97   |             0.958 |           0.207  |            0.983  |            0.987  |           0.876  |
| HybridODE-MLP 4b Veff (v2)        |                     5.78 |                     6.92 |                    16.4 |                     5.1  |                     2.49 |                   11.4  |            0.946  |             0.941 |           0.732  |            0.96   |            0.99   |           0.731  |
| Latent ODE (B6)                   |                     6.88 |                     9.28 |                   110   |                     6.24 |                     6.11 |                   40.7  |            0.921  |             0.898 |         -18.3    |            0.943  |            0.945  |          -2.61   |
| Static MLP (B3)                   |                    23.4  |                    20.6  |                    36   |                    24.8  |                    25.1  |                   21.7  |            0.0755 |             0.462 |          -0.425  |            0.066  |            0.0502 |           0.0285 |


### Paired tests, main model vs each other model (positive improvement = main better; trajectory level, seed-averaged)

Within-range folds only: n = 4 trajectories, so the smallest possible two-sided sign-test or Wilcoxon p is 0.125. These tests cannot reach 0.05; read the effect sizes and win counts.

| metric         | vs                                |   n |   mean_improvement |     ci_low |    ci_high |      p_t |   p_wilcoxon |   p_sign | main_better   |
|:---------------|:----------------------------------|----:|-------------------:|-----------:|-----------:|---------:|-------------:|---------:|:--------------|
| R2_id          | Bernards-type (B1)                |   4 |           0.249    |  -0.312    |   0.81     | 0.253    |        0.125 |    0.125 | 4/4           |
| R2_id          | Bisquert-type (B2)                |   4 |           0.68     |  -0.575    |   1.93     | 0.183    |        0.125 |    0.125 | 4/4           |
| R2_id          | Bounded KAN-GRU (B5)              |   4 |           0.361    |  -0.314    |   1.04     | 0.187    |        0.125 |    0.125 | 4/4           |
| R2_id          | Compact closed-form 4b Veff (C1)  |   4 |          -0.0177   |  -0.129    |   0.0936   | 0.647    |        0.625 |    0.625 | 1/4           |
| R2_id          | Diffusion-type (B7)               |   4 |          -0.0134   |  -0.07     |   0.0432   | 0.507    |        0.625 |    0.625 | 1/4           |
| R2_id          | GRU (B4)                          |   4 |           0.0183   |  -0.158    |   0.194    | 0.762    |        0.875 |    1     | 2/4           |
| R2_id          | HybridODE-KAN 1-branch (abl.)     |   4 |           0.352    |   0.0472   |   0.658    | 0.0349   |        0.125 |    0.125 | 4/4           |
| R2_id          | HybridODE-KAN 4-branch (var.)     |   4 |          -0.0718   |  -0.154    |   0.0103   | 0.0687   |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-KAN 4b Veff (v2)        |   4 |          -0.0607   |  -0.121    |  -0.000595 | 0.0488   |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-KAN 4b Veff (v3)        |   4 |          -0.0596   |  -0.121    |   0.00218  | 0.0546   |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |          -0.067    |  -0.148    |   0.0137   | 0.0776   |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |          -0.0636   |  -0.131    |   0.0034   | 0.0567   |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-KAN no-Ig loss (abl.)   |   4 |          -0.00802  |  -0.0724   |   0.0563   | 0.718    |        0.625 |    1     | 2/4           |
| R2_id          | HybridODE-KAN no-res (abl.)       |   4 |          -0.0496   |  -0.169    |   0.0693   | 0.276    |        0.375 |    0.625 | 1/4           |
| R2_id          | HybridODE-MLP (abl.)              |   4 |          -0.0666   |  -0.158    |   0.0245   | 0.102    |        0.125 |    0.125 | 0/4           |
| R2_id          | HybridODE-MLP 4b Veff (v2)        |   4 |          -0.0488   |  -0.141    |   0.0434   | 0.191    |        0.25  |    0.625 | 1/4           |
| R2_id          | Latent ODE (B6)                   |   4 |          -0.00405  |  -0.13     |   0.122    | 0.925    |        0.875 |    1     | 2/4           |
| R2_id          | Static MLP (B3)                   |   4 |           0.613    |   0.239    |   0.987    | 0.0137   |        0.125 |    0.125 | 4/4           |
| R2_ig          | Bernards-type (B1)                |   4 |           0.151    |   0.0915   |   0.209    | 0.0039   |        0.125 |    0.125 | 4/4           |
| R2_ig          | Bisquert-type (B2)                |   4 |           0.144    |   0.0726   |   0.215    | 0.00763  |        0.125 |    0.125 | 4/4           |
| R2_ig          | Bounded KAN-GRU (B5)              |   4 |           0.00708  |  -0.00231  |   0.0165   | 0.0958   |        0.25  |    0.625 | 3/4           |
| R2_ig          | Compact closed-form 4b Veff (C1)  |   4 |           0.016    |  -0.031    |   0.063    | 0.357    |        0.375 |    0.625 | 3/4           |
| R2_ig          | Diffusion-type (B7)               |   4 |           0.0638   |  -0.0343   |   0.162    | 0.13     |        0.25  |    0.625 | 3/4           |
| R2_ig          | GRU (B4)                          |   4 |           0.00133  |  -0.0064   |   0.00907  | 0.622    |        0.875 |    1     | 2/4           |
| R2_ig          | HybridODE-KAN 1-branch (abl.)     |   4 |           0.0796   |   0.0657   |   0.0935   | 0.000361 |        0.125 |    0.125 | 4/4           |
| R2_ig          | HybridODE-KAN 4-branch (var.)     |   4 |          -0.00591  |  -0.0131   |   0.00124  | 0.0782   |        0.125 |    0.125 | 0/4           |
| R2_ig          | HybridODE-KAN 4b Veff (v2)        |   4 |           0.00588  |  -0.0158   |   0.0275   | 0.451    |        0.625 |    0.625 | 3/4           |
| R2_ig          | HybridODE-KAN 4b Veff (v3)        |   4 |           0.0033   |  -0.0198   |   0.0264   | 0.68     |        0.625 |    0.625 | 3/4           |
| R2_ig          | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |          -0.00205  |  -0.00691  |   0.00282  | 0.273    |        0.375 |    0.625 | 1/4           |
| R2_ig          | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |           8.51e-05 |  -0.0211   |   0.0213   | 0.991    |        1     |    1     | 2/4           |
| R2_ig          | HybridODE-KAN no-Ig loss (abl.)   |   4 |           1.03     |   0.71     |   1.36     | 0.00204  |        0.125 |    0.125 | 4/4           |
| R2_ig          | HybridODE-KAN no-res (abl.)       |   4 |           0.00288  |  -0.00927  |   0.015    | 0.505    |        0.875 |    1     | 2/4           |
| R2_ig          | HybridODE-MLP (abl.)              |   4 |           0.00149  |  -0.0149   |   0.0178   | 0.791    |        0.625 |    1     | 2/4           |
| R2_ig          | HybridODE-MLP 4b Veff (v2)        |   4 |           0.00821  |  -0.0288   |   0.0452   | 0.531    |        0.625 |    1     | 2/4           |
| R2_ig          | Latent ODE (B6)                   |   4 |           0.0385   |   0.0278   |   0.0492   | 0.00144  |        0.125 |    0.125 | 4/4           |
| R2_ig          | Static MLP (B3)                   |   4 |           0.924    |   0.891    |   0.958    | 3.29e-06 |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_id   | Bernards-type (B1)                |   4 |           7.48     |  -5.47     |  20.4      | 0.163    |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_id   | Bisquert-type (B2)                |   4 |          14.7      |  -7.67     |  37.1      | 0.127    |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_id   | Bounded KAN-GRU (B5)              |   4 |           8.95     |  -3.57     |  21.5      | 0.107    |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_id   | Compact closed-form 4b Veff (C1)  |   4 |          -0.0947   |  -4.16     |   3.97     | 0.946    |        1     |    1     | 2/4           |
| NRMSE_pct_id   | Diffusion-type (B7)               |   4 |           0.202    |  -1.94     |   2.34     | 0.784    |        0.875 |    1     | 2/4           |
| NRMSE_pct_id   | GRU (B4)                          |   4 |           1.49     |  -3.98     |   6.96     | 0.449    |        0.625 |    1     | 2/4           |
| NRMSE_pct_id   | HybridODE-KAN 1-branch (abl.)     |   4 |           9.46     |   4.53     |  14.4      | 0.00884  |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_id   | HybridODE-KAN 4-branch (var.)     |   4 |          -2.77     |  -4.52     |  -1.02     | 0.0151   |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff (v2)        |   4 |          -2.09     |  -3.32     |  -0.852    | 0.0126   |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff (v3)        |   4 |          -2.05     |  -2.95     |  -1.15     | 0.00546  |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |          -2.48     |  -4.36     |  -0.61     | 0.0243   |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |          -2.25     |  -3.31     |  -1.19     | 0.00669  |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-KAN no-Ig loss (abl.)   |   4 |           0.42     |  -1.39     |   2.23     | 0.513    |        0.625 |    1     | 2/4           |
| NRMSE_pct_id   | HybridODE-KAN no-res (abl.)       |   4 |          -1.63     |  -5.32     |   2.06     | 0.254    |        0.25  |    0.625 | 1/4           |
| NRMSE_pct_id   | HybridODE-MLP (abl.)              |   4 |          -2.44     |  -4.69     |  -0.195    | 0.0407   |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_id   | HybridODE-MLP 4b Veff (v2)        |   4 |          -1.52     |  -4.18     |   1.14     | 0.166    |        0.25  |    0.625 | 1/4           |
| NRMSE_pct_id   | Latent ODE (B6)                   |   4 |           0.76     |  -2.95     |   4.47     | 0.561    |        0.625 |    0.625 | 3/4           |
| NRMSE_pct_id   | Static MLP (B3)                   |   4 |          14.1      |   9.7      |  18.5      | 0.00201  |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | Bernards-type (B1)                |   4 |           7.22     |   5.7      |   8.74     | 0.000624 |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | Bisquert-type (B2)                |   4 |           6.98     |   5.29     |   8.68     | 0.000957 |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | Bounded KAN-GRU (B5)              |   4 |           0.728    |  -0.251    |   1.71     | 0.0988   |        0.25  |    0.625 | 3/4           |
| NRMSE_pct_ig   | Compact closed-form 4b Veff (C1)  |   4 |           1.14     |  -2.69     |   4.98     | 0.413    |        0.375 |    0.625 | 3/4           |
| NRMSE_pct_ig   | Diffusion-type (B7)               |   4 |           3.65     |  -1.72     |   9.02     | 0.119    |        0.25  |    0.625 | 3/4           |
| NRMSE_pct_ig   | GRU (B4)                          |   4 |           0.246    |  -0.505    |   0.997    | 0.374    |        0.375 |    0.625 | 3/4           |
| NRMSE_pct_ig   | HybridODE-KAN 1-branch (abl.)     |   4 |           4.7      |   3.87     |   5.53     | 0.000369 |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | HybridODE-KAN 4-branch (var.)     |   4 |          -0.652    |  -1.63     |   0.322    | 0.123    |        0.125 |    0.125 | 0/4           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff (v2)        |   4 |           0.552    |  -1.4      |   2.51     | 0.435    |        0.625 |    0.625 | 3/4           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff (v3)        |   4 |           0.326    |  -1.73     |   2.38     | 0.649    |        0.625 |    0.625 | 3/4           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |          -0.226    |  -0.779    |   0.327    | 0.284    |        0.375 |    0.625 | 1/4           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |          -0.00312  |  -1.93     |   1.92     | 0.996    |        1     |    1     | 2/4           |
| NRMSE_pct_ig   | HybridODE-KAN no-Ig loss (abl.)   |   4 |          23.1      |  17.2      |  28.9      | 0.00109  |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | HybridODE-KAN no-res (abl.)       |   4 |           0.157    |  -0.656    |   0.97     | 0.583    |        0.875 |    1     | 2/4           |
| NRMSE_pct_ig   | HybridODE-MLP (abl.)              |   4 |           0.1      |  -1.2      |   1.4      | 0.821    |        0.625 |    1     | 2/4           |
| NRMSE_pct_ig   | HybridODE-MLP 4b Veff (v2)        |   4 |           0.616    |  -2.54     |   3.77     | 0.578    |        0.625 |    1     | 2/4           |
| NRMSE_pct_ig   | Latent ODE (B6)                   |   4 |           2.78     |   2.05     |   3.52     | 0.00121  |        0.125 |    0.125 | 4/4           |
| NRMSE_pct_ig   | Static MLP (B3)                   |   4 |          21.7      |  19.4      |  24        | 8.13e-05 |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Bernards-type (B1)                |   4 |          35.3      |  34        |  36.6      | 3.33e-06 |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Bisquert-type (B2)                |   4 |          45.6      |  25.1      |  66        | 0.00578  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Bounded KAN-GRU (B5)              |   4 |          30.8      |  21.3      |  40.3      | 0.00196  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Compact closed-form 4b Veff (C1)  |   4 |           3.5      |  -1.95     |   8.95     | 0.133    |        0.25  |    0.625 | 3/4           |
| charge_err_pct | Diffusion-type (B7)               |   4 |          36.5      |  25.4      |  47.6      | 0.00186  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | GRU (B4)                          |   4 |          88.9      |  69.3      | 109        | 0.000727 |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN 1-branch (abl.)     |   4 |          20        |  -5.05     |  45        | 0.0847   |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN 4-branch (var.)     |   4 |          -7.57     | -12.1      |  -3.02     | 0.0131   |        0.125 |    0.125 | 0/4           |
| charge_err_pct | HybridODE-KAN 4b Veff (v2)        |   4 |          27.4      |  18        |  36.8      | 0.00267  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN 4b Veff (v3)        |   4 |          34.7      |  18.6      |  50.7      | 0.00634  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |           3.42     | -27.7      |  34.6      | 0.75     |        0.625 |    1     | 2/4           |
| charge_err_pct | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |          36.2      |  14.7      |  57.8      | 0.0128   |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN no-Ig loss (abl.)   |   4 |          51.9      |  40.5      |  63.3      | 0.000717 |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-KAN no-res (abl.)       |   4 |           2.43     |  -2.97     |   7.83     | 0.248    |        0.25  |    0.625 | 3/4           |
| charge_err_pct | HybridODE-MLP (abl.)              |   4 |          11.8      |   7.69     |  15.9      | 0.00275  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | HybridODE-MLP 4b Veff (v2)        |   4 |          16.3      |   9.14     |  23.5      | 0.00544  |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Latent ODE (B6)                   |   4 |          30.1      |  18.3      |  41.9      | 0.0039   |        0.125 |    0.125 | 4/4           |
| charge_err_pct | Static MLP (B3)                   |   4 |          82.6      |  77        |  88.3      | 2.14e-05 |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | Bernards-type (B1)                |   4 |           0.563    |   0.506    |   0.62     | 7.06e-05 |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | Bisquert-type (B2)                |   4 |           0.429    |   0.161    |   0.696    | 0.0146   |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | Bounded KAN-GRU (B5)              |   4 |           0.0675   |  -0.000924 |   0.136    | 0.0517   |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | Compact closed-form 4b Veff (C1)  |   4 |           0.0357   |  -0.0315   |   0.103    | 0.189    |        0.25  |    0.625 | 3/4           |
| ig_t50_err_dec | Diffusion-type (B7)               |   4 |           0.207    |   0.0923   |   0.322    | 0.0105   |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | GRU (B4)                          |   4 |          -0.0348   |  -0.0707   |   0.00121  | 0.0543   |        0.125 |    0.125 | 0/4           |
| ig_t50_err_dec | HybridODE-KAN 1-branch (abl.)     |   4 |           0.583    |   0.43     |   0.735    | 0.0012   |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | HybridODE-KAN 4-branch (var.)     |   4 |          -0.0437   |  -0.107    |   0.0195   | 0.115    |        0.125 |    0.125 | 0/4           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff (v2)        |   4 |           0.0633   |  -0.0581   |   0.185    | 0.196    |        0.375 |    0.625 | 3/4           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff (v3)        |   4 |           0.0477   |  -0.0382   |   0.134    | 0.175    |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff+Vd (v3)     |   4 |          -0.0347   |  -0.0575   |  -0.0119   | 0.0167   |        0.125 |    0.125 | 0/4           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff+leakVd (v2) |   4 |           0.0547   |  -0.0692   |   0.179    | 0.254    |        0.375 |    0.625 | 3/4           |
| ig_t50_err_dec | HybridODE-KAN no-Ig loss (abl.)   |   4 |           0.405    |   0.134    |   0.675    | 0.0176   |        0.125 |    0.125 | 4/4           |
| ig_t50_err_dec | HybridODE-KAN no-res (abl.)       |   4 |          -0.0075   |  -0.0626   |   0.0476   | 0.694    |        0.875 |    0.625 | 3/4           |
| ig_t50_err_dec | HybridODE-MLP (abl.)              |   4 |           0.0447   |  -0.105    |   0.194    | 0.412    |        0.625 |    1     | 2/4           |
| ig_t50_err_dec | HybridODE-MLP 4b Veff (v2)        |   4 |          -0.0347   |  -0.0869   |   0.0174   | 0.124    |        0.125 |    0.125 | 0/4           |
| ig_t50_err_dec | Latent ODE (B6)                   |   4 |           0.293    |   0.257    |   0.329    | 0.000122 |        0.125 |    0.125 | 4/4           |


All six trajectories (includes the extrapolation fold; rank-based p-values are the meaningful ones here):

| metric         | vs                                |   n |   p_wilcoxon |   p_sign | main_better   |
|:---------------|:----------------------------------|----:|-------------:|---------:|:--------------|
| R2_id          | Bernards-type (B1)                |   6 |       1      |   0.688  | 4/6           |
| R2_id          | Bisquert-type (B2)                |   6 |       0.438  |   0.219  | 5/6           |
| R2_id          | Bounded KAN-GRU (B5)              |   6 |       0.0312 |   0.0312 | 6/6           |
| R2_id          | Compact closed-form 4b Veff (C1)  |   6 |       0.156  |   0.219  | 1/6           |
| R2_id          | Diffusion-type (B7)               |   6 |       0.156  |   0.219  | 1/6           |
| R2_id          | GRU (B4)                          |   6 |       0.688  |   0.688  | 2/6           |
| R2_id          | HybridODE-KAN 1-branch (abl.)     |   6 |       0.0312 |   0.0312 | 6/6           |
| R2_id          | HybridODE-KAN 4-branch (var.)     |   6 |       0.438  |   0.219  | 1/6           |
| R2_id          | HybridODE-KAN 4b Veff (v2)        |   6 |       0.0312 |   0.0312 | 0/6           |
| R2_id          | HybridODE-KAN 4b Veff (v3)        |   6 |       0.0312 |   0.0312 | 0/6           |
| R2_id          | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       0.0312 |   0.0312 | 0/6           |
| R2_id          | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.0312 |   0.0312 | 0/6           |
| R2_id          | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.562  |   0.688  | 4/6           |
| R2_id          | HybridODE-KAN no-res (abl.)       |   6 |       0.0938 |   0.219  | 1/6           |
| R2_id          | HybridODE-MLP (abl.)              |   6 |       0.0312 |   0.0312 | 0/6           |
| R2_id          | HybridODE-MLP 4b Veff (v2)        |   6 |       0.0625 |   0.219  | 1/6           |
| R2_id          | Latent ODE (B6)                   |   6 |       0.219  |   0.688  | 2/6           |
| R2_id          | Static MLP (B3)                   |   6 |       0.562  |   0.688  | 4/6           |
| R2_ig          | Bernards-type (B1)                |   6 |       1      |   0.688  | 4/6           |
| R2_ig          | Bisquert-type (B2)                |   6 |       1      |   0.688  | 4/6           |
| R2_ig          | Bounded KAN-GRU (B5)              |   6 |       0.844  |   1      | 3/6           |
| R2_ig          | Compact closed-form 4b Veff (C1)  |   6 |       0.688  |   1      | 3/6           |
| R2_ig          | Diffusion-type (B7)               |   6 |       0.844  |   1      | 3/6           |
| R2_ig          | GRU (B4)                          |   6 |       1      |   1      | 3/6           |
| R2_ig          | HybridODE-KAN 1-branch (abl.)     |   6 |       0.438  |   0.219  | 5/6           |
| R2_ig          | HybridODE-KAN 4-branch (var.)     |   6 |       0.312  |   0.219  | 1/6           |
| R2_ig          | HybridODE-KAN 4b Veff (v2)        |   6 |       0.562  |   1      | 3/6           |
| R2_ig          | HybridODE-KAN 4b Veff (v3)        |   6 |       0.562  |   1      | 3/6           |
| R2_ig          | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       0.0938 |   0.219  | 1/6           |
| R2_ig          | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.312  |   0.688  | 4/6           |
| R2_ig          | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.0312 |   0.0312 | 6/6           |
| R2_ig          | HybridODE-KAN no-res (abl.)       |   6 |       1      |   1      | 3/6           |
| R2_ig          | HybridODE-MLP (abl.)              |   6 |       0.562  |   0.688  | 2/6           |
| R2_ig          | HybridODE-MLP 4b Veff (v2)        |   6 |       0.562  |   0.688  | 2/6           |
| R2_ig          | Latent ODE (B6)                   |   6 |       0.312  |   0.219  | 5/6           |
| R2_ig          | Static MLP (B3)                   |   6 |       0.438  |   0.219  | 5/6           |
| NRMSE_pct_id   | Bernards-type (B1)                |   6 |       1      |   0.688  | 4/6           |
| NRMSE_pct_id   | Bisquert-type (B2)                |   6 |       0.438  |   0.219  | 5/6           |
| NRMSE_pct_id   | Bounded KAN-GRU (B5)              |   6 |       0.0312 |   0.0312 | 6/6           |
| NRMSE_pct_id   | Compact closed-form 4b Veff (C1)  |   6 |       0.312  |   0.688  | 2/6           |
| NRMSE_pct_id   | Diffusion-type (B7)               |   6 |       0.438  |   0.688  | 2/6           |
| NRMSE_pct_id   | GRU (B4)                          |   6 |       0.844  |   0.688  | 2/6           |
| NRMSE_pct_id   | HybridODE-KAN 1-branch (abl.)     |   6 |       0.0312 |   0.0312 | 6/6           |
| NRMSE_pct_id   | HybridODE-KAN 4-branch (var.)     |   6 |       0.438  |   0.219  | 1/6           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff (v2)        |   6 |       0.0312 |   0.0312 | 0/6           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff (v3)        |   6 |       0.0312 |   0.0312 | 0/6           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       0.0312 |   0.0312 | 0/6           |
| NRMSE_pct_id   | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.0312 |   0.0312 | 0/6           |
| NRMSE_pct_id   | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.156  |   0.688  | 4/6           |
| NRMSE_pct_id   | HybridODE-KAN no-res (abl.)       |   6 |       0.0625 |   0.219  | 1/6           |
| NRMSE_pct_id   | HybridODE-MLP (abl.)              |   6 |       0.0312 |   0.0312 | 0/6           |
| NRMSE_pct_id   | HybridODE-MLP 4b Veff (v2)        |   6 |       0.0625 |   0.219  | 1/6           |
| NRMSE_pct_id   | Latent ODE (B6)                   |   6 |       0.688  |   1      | 3/6           |
| NRMSE_pct_id   | Static MLP (B3)                   |   6 |       0.562  |   0.688  | 4/6           |
| NRMSE_pct_ig   | Bernards-type (B1)                |   6 |       0.562  |   0.688  | 4/6           |
| NRMSE_pct_ig   | Bisquert-type (B2)                |   6 |       0.562  |   0.688  | 4/6           |
| NRMSE_pct_ig   | Bounded KAN-GRU (B5)              |   6 |       0.844  |   1      | 3/6           |
| NRMSE_pct_ig   | Compact closed-form 4b Veff (C1)  |   6 |       0.688  |   1      | 3/6           |
| NRMSE_pct_ig   | Diffusion-type (B7)               |   6 |       0.844  |   1      | 3/6           |
| NRMSE_pct_ig   | GRU (B4)                          |   6 |       0.688  |   0.688  | 4/6           |
| NRMSE_pct_ig   | HybridODE-KAN 1-branch (abl.)     |   6 |       0.312  |   0.219  | 5/6           |
| NRMSE_pct_ig   | HybridODE-KAN 4-branch (var.)     |   6 |       0.312  |   0.219  | 1/6           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff (v2)        |   6 |       0.562  |   1      | 3/6           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff (v3)        |   6 |       0.562  |   1      | 3/6           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       0.0938 |   0.219  | 1/6           |
| NRMSE_pct_ig   | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.312  |   0.688  | 4/6           |
| NRMSE_pct_ig   | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.0312 |   0.0312 | 6/6           |
| NRMSE_pct_ig   | HybridODE-KAN no-res (abl.)       |   6 |       1      |   1      | 3/6           |
| NRMSE_pct_ig   | HybridODE-MLP (abl.)              |   6 |       0.562  |   0.688  | 2/6           |
| NRMSE_pct_ig   | HybridODE-MLP 4b Veff (v2)        |   6 |       0.562  |   0.688  | 2/6           |
| NRMSE_pct_ig   | Latent ODE (B6)                   |   6 |       0.312  |   0.219  | 5/6           |
| NRMSE_pct_ig   | Static MLP (B3)                   |   6 |       0.438  |   0.219  | 5/6           |
| charge_err_pct | Bernards-type (B1)                |   6 |       0.0625 |   0.219  | 5/6           |
| charge_err_pct | Bisquert-type (B2)                |   6 |       0.156  |   0.219  | 5/6           |
| charge_err_pct | Bounded KAN-GRU (B5)              |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | Compact closed-form 4b Veff (C1)  |   6 |       0.156  |   0.688  | 4/6           |
| charge_err_pct | Diffusion-type (B7)               |   6 |       0.0625 |   0.219  | 5/6           |
| charge_err_pct | GRU (B4)                          |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-KAN 1-branch (abl.)     |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-KAN 4-branch (var.)     |   6 |       0.312  |   0.219  | 1/6           |
| charge_err_pct | HybridODE-KAN 4b Veff (v2)        |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-KAN 4b Veff (v3)        |   6 |       0.0625 |   0.219  | 5/6           |
| charge_err_pct | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       1      |   0.688  | 2/6           |
| charge_err_pct | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-KAN no-res (abl.)       |   6 |       0.0625 |   0.219  | 5/6           |
| charge_err_pct | HybridODE-MLP (abl.)              |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | HybridODE-MLP 4b Veff (v2)        |   6 |       0.0312 |   0.0312 | 6/6           |
| charge_err_pct | Latent ODE (B6)                   |   6 |       0.219  |   0.219  | 5/6           |
| charge_err_pct | Static MLP (B3)                   |   6 |       0.0312 |   0.0312 | 6/6           |
| ig_t50_err_dec | Bernards-type (B1)                |   6 |       0.0625 |   0.219  | 5/6           |
| ig_t50_err_dec | Bisquert-type (B2)                |   6 |       0.0625 |   0.219  | 5/6           |
| ig_t50_err_dec | Bounded KAN-GRU (B5)              |   6 |       0.312  |   0.219  | 5/6           |
| ig_t50_err_dec | Compact closed-form 4b Veff (C1)  |   6 |       0.562  |   0.688  | 4/6           |
| ig_t50_err_dec | Diffusion-type (B7)               |   6 |       0.156  |   0.219  | 5/6           |
| ig_t50_err_dec | GRU (B4)                          |   6 |       1      |   0.688  | 2/6           |
| ig_t50_err_dec | HybridODE-KAN 1-branch (abl.)     |   6 |       0.0938 |   0.219  | 5/6           |
| ig_t50_err_dec | HybridODE-KAN 4-branch (var.)     |   6 |       1      |   0.688  | 2/6           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff (v2)        |   6 |       0.219  |   0.688  | 4/6           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff (v3)        |   6 |       0.562  |   0.688  | 4/6           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff+Vd (v3)     |   6 |       1      |   0.688  | 2/6           |
| ig_t50_err_dec | HybridODE-KAN 4b Veff+leakVd (v2) |   6 |       0.312  |   0.688  | 4/6           |
| ig_t50_err_dec | HybridODE-KAN no-Ig loss (abl.)   |   6 |       0.0625 |   0.219  | 5/6           |
| ig_t50_err_dec | HybridODE-KAN no-res (abl.)       |   6 |       0.219  |   0.219  | 5/6           |
| ig_t50_err_dec | HybridODE-MLP (abl.)              |   6 |       0.688  |   1      | 3/6           |
| ig_t50_err_dec | HybridODE-MLP 4b Veff (v2)        |   6 |       0.438  |   0.219  | 1/6           |
| ig_t50_err_dec | Latent ODE (B6)                   |   6 |       0.0312 |   0.0312 | 6/6           |


### Temporal-order controls (main model)

| condition   |   ('R2_id', 'mean') |   ('R2_id', 'std') |   ('R2_ig', 'mean') |   ('R2_ig', 'std') |
|:------------|--------------------:|-------------------:|--------------------:|-------------------:|
| normal      |              -10.45 |              25.82 |            -0.08638 |             2.644  |
| reversed    |              -14.26 |              31.07 |            -1.368   |             0.2617 |
| shuffled    |              -14.92 |              29.89 |            -5.619   |             6.256  |


## D1 gate-voltage extrapolation (train on the 0.3 V step, score the 0.5 V step)

| model                            |    R2_id |     R2_ig |   NRMSE_pct_id |   NRMSE_pct_ig |   charge_err_pct |   ig_t50_err_dec |   id_settle_err_pct |
|:---------------------------------|---------:|----------:|---------------:|---------------:|-----------------:|-----------------:|--------------------:|
| Diffusion-type (B7)              |   -1.037 |   0.09535 |          36.38 |          21.44 |            73.79 |           0.7051 |               41.47 |
| HybridODE-MLP (abl.)             |   -3.508 |  -0.559   |          51.26 |          26.68 |            34.58 |           0.8439 |               54.99 |
| HybridODE-MLP 4b Veff (v2)       |   -4.793 |  -0.3364  |          58.38 |          25.38 |            65.21 |           0.6386 |               55.78 |
| Compact closed-form 4b Veff (C1) |   -6.676 |   0.3183  |          69.98 |          20.6  |            46.4  |           0.4849 |               66.36 |
| HybridODE-KAN 4-branch (var.)    |   -8.41  |  -9.774   |          71.08 |          70.08 |            79.44 |           0.6679 |               66.72 |
| HybridODE-KAN 4b Veff+Vd (v3)    |   -9.128 | -13.63    |          74.15 |          88.62 |            74.74 |           0.3168 |               56.73 |
| Bernards-type (B1)               |   -9.71  |  -5.429   |          74.79 |          55.77 |            72.83 |           0.9064 |               79.09 |
| HybridODE-KAN 4b Veff (v3)       |  -14.02  |  -3.102   |          74.45 |          41.97 |           129.7  |           0.5135 |               67.65 |
| HybridODE-KAN (main)             |  -17.04  |  -9.428   |          89.97 |          76.6  |            94.76 |           0.5435 |               73.54 |
| Bisquert-type (B2)               |  -23.65  |   0.2873  |         112.6  |          21.66 |            92.94 |           0.4223 |              110.7  |
| HybridODE-KAN 4b Veff (v2)       |  -26.13  |  -5.772   |         108.4  |          58.34 |           149.7  |           0.9886 |               94.11 |
| Bounded KAN-GRU (B5)             |  -95.06  |  -0.4062  |         202.9  |          25.42 |            82.4  |           1.544  |              149.8  |
| GRU (B4)                         | -118.9   |   0.4305  |         236.2  |          17.98 |           209.5  |           1.104  |              173.4  |
| Latent ODE (B6)                  | -197.8   |  -3.763   |         278.9  |          44.57 |            42.91 |           0.826  |              213.4  |


## D2 external test (Chalmers; recalibration on cycle 1, test on cycle 2)

Extra metrics: R2_id_lowpass = drain current after a 0.5 s moving average (the DC sweep); R2_*_10Hz_amp = amplitude of the 10 Hz response from a sliding lock-in (transconductance and gate admittance); ig_phase_err_deg = median absolute error of the gate-current phase relative to V_g.

| model                            |   R2_id mean |   R2_id std |   R2_ig mean |   R2_ig std |   NRMSE_pct_id mean |   NRMSE_pct_id std |   NRMSE_pct_ig mean |   NRMSE_pct_ig std |   R2_id_lowpass mean |   R2_id_lowpass std |   R2_id_10Hz_amp mean |   R2_id_10Hz_amp std |   R2_ig_10Hz_amp mean |   R2_ig_10Hz_amp std |   ig_phase_err_deg mean |   ig_phase_err_deg std |
|:---------------------------------|-------------:|------------:|-------------:|------------:|--------------------:|-------------------:|--------------------:|-------------------:|---------------------:|--------------------:|----------------------:|---------------------:|----------------------:|---------------------:|------------------------:|-----------------------:|
| L2 full fine-tune [d2v3]         |      0.9974  |   0.0006964 |      0.9693  |    0.002161 |               1.107 |            0.1485  |               3.661 |            0.128   |              0.9983  |           0.0008558 |               0.8229  |             0.1621   |               0.9718  |             0.007447 |                   7.619 |                 2.836  |
| L2 full fine-tune                |      0.9967  |   0.0004884 |      0.9755  |    0.001589 |               1.256 |            0.09262 |               3.27  |            0.105   |              0.9983  |           0.0009973 |               0.6222  |             0.0733   |               0.9757  |             0.001162 |                   3.553 |                 0.3636 |
| L3 from scratch [d2v3ac]         |      0.9963  |   0.001744  |      0.3149  |    0.1469   |               1.302 |            0.3328  |              17.22  |            1.923   |              0.9966  |           0.001709  |               0.9675  |             0.01261  |              -0.3171  |             0.3873   |                  33.93  |                 8.448  |
| L2 full fine-tune [d2v3ac]       |      0.9958  |   0.001209  |      0.9666  |    0.01572  |               1.406 |            0.2154  |               3.753 |            0.8654  |              0.9959  |           0.001179  |               0.9886  |             0.01044  |               0.9697  |             0.01229  |                   8.576 |                 0.6251 |
| GRU (B4)                         |      0.9914  |   0.0008317 |      0.0362  |    0.03586  |               2.038 |            0.09817 |              20.51  |            0.3836  |              0.993   |           0.0005235 |               0.759   |             0.2085   |              -1.217   |             0.09917  |                  26.07  |                 4.471  |
| L3 from scratch [d2c1ac]         |      0.9902  |   0         |      0.08898 |    0        |               2.174 |            0       |              19.94  |            0       |              0.9903  |           0         |               0.9902  |             0        |              -0.8714  |             0        |                  31.3   |                 0      |
| L2 full fine-tune [d2c1]         |      0.9825  |   0         |      0.9357  |    0        |               2.906 |            0       |               5.296 |            0       |              0.9877  |           0         |               0.2612  |             0        |               0.9295  |             0        |                  11.34  |                 0      |
| L2 full fine-tune [d2c1ac]       |      0.9796  |   0         |      0.6437  |    0        |               3.141 |            0       |              12.47  |            0       |              0.9807  |           0         |               0.8012  |             0        |               0.5339  |             0        |                  12.18  |                 0      |
| L3 from scratch [d2v3]           |      0.9714  |   0.002129  |      0.9754  |    0.002244 |               3.714 |            0.1374  |               3.277 |            0.1504  |              0.999   |           0.0004396 |              -7.059   |             0.7083   |               0.972   |             0.001158 |                   3.303 |                 0.4592 |
| L3 from scratch                  |      0.9655  |   0.003367  |      0.9717  |    0.002864 |               4.078 |            0.1991  |               3.513 |            0.1801  |              0.9975  |           0.0003689 |              -8.562   |             1.126    |               0.9693  |             0.003004 |                   4.893 |                 1.4    |
| L3 from scratch [d2c1]           |      0.9634  |   0         |      0.9457  |    0        |               4.206 |            0       |               4.866 |            0       |              0.9972  |           0         |              -9.416   |             0        |               0.9239  |             0        |                   8.777 |                 0      |
| HybridODE-MLP from scratch       |      0.9254  |   0.005943  |      0.9417  |    0.003053 |               6     |            0.2383  |               5.044 |            0.133   |              0.9645  |           0.007617  |             -10.42    |             0.6862   |               0.8883  |             0.007675 |                   9.991 |                 4.48   |
| Diffusion-type (B7) [d2b7]       |      0.8556  |   0         |      0.8614  |    0        |               8.349 |            0       |               7.777 |            0       |              0.88    |           0         |              -5.924   |             0        |               0.7807  |             0        |                  10.19  |                 0      |
| L1 physical recalibration [d2v3] |      0.5963  |   0.0451    |      0.1176  |    0.02036  |              13.95  |            0.7874  |              19.62  |            0.2262  |              0.5967  |           0.04521   |               0.4065  |             0.05032  |              -0.5955  |             0.1108   |                  53.83  |                 1.427  |
| L1 physical recalibration [d2c1] |      0.5588  |   0         |      0.03437 |    0        |              14.6   |            0       |              20.53  |            0       |              0.5594  |           0         |               0.1404  |             0        |              -1.107   |             0        |                  47.08  |                 0      |
| Bernards-type (B1)               |      0.01614 |   0.0957    |      0.5486  |    0.00272  |              21.78  |            1.061   |              14.04  |            0.04226 |              0.04111 |           0.09822   |              -8.484   |             0.9479   |              -0.01011 |             0.007041 |                   6.786 |                 0.132  |
| L1 physical recalibration        |     -0.03194 |   0.0299    |      0.131   |    0.02141  |              22.32  |            0.3235  |              19.47  |            0.2407  |             -0.03258 |           0.02995   |              -0.09664 |             0.263    |              -0.4169  |             0.08041  |                  68.89  |                16.9    |
| L0 scale only                    |     -0.1314  |   0.01025   |     -0.01228 |    0.006193 |              23.37  |            0.1058  |              21.02  |            0.06426 |             -0.1319  |           0.01027   |              -0.3558  |             0.003371 |              -1.274   |             0.007303 |                  62.39  |                 6.958  |


## D1b Fig. S6 second device (train V_d ±0.1, ±0.7; test ±0.3, ±1.2)

Channel assignment for this set is inferred (see data card). R² of I_d is not meaningful for the negative-V_d traces whose drain current hardly changes; use NRMSE and MAE.

| model                      |     R2_id |   R2_ig |   NRMSE_pct_id |   NRMSE_pct_ig |   MAE_A_id |   charge_err_pct |   ig_t50_err_dec |
|:---------------------------|----------:|--------:|---------------:|---------------:|-----------:|-----------------:|-----------------:|
| L3 from scratch            |    -3.245 |  0.7431 |          44.68 |          14.26 |  1.874e-05 |            78.77 |           0.4089 |
| GRU (B4)                   |   -36.16  |  0.8567 |         133.3  |          11.62 |  3.22e-05  |           100.1  |           1.459  |
| L2 full fine-tune          |  -340.1   |  0.7822 |         233.4  |          13.07 |  5.549e-05 |            30.79 |           0.3244 |
| HybridODE-MLP from scratch |  -292.5   |  0.7391 |         359.7  |          14.54 |  0.0001561 |            76.64 |           0.3616 |
| L1 physical recalibration  |  -837.7   |  0.6926 |         568.1  |          16.17 |  0.0003148 |            79.07 |           0.2654 |
| Bernards-type (B1)         | -1511     |  0.7634 |         798.7  |          13.65 |  0.0002636 |            64.83 |           0.1635 |
| L0 scale only              | -2233     | -6.424  |        1170    |          85.79 |  0.0007013 |            61.13 |           0.3731 |
