# oect-compact-model

Code, fitted parameters and Verilog-A release for a charge-conserving compact model of organic electrochemical
transistors (OECTs), fitted to measured gate-step transients and tested on four more public data sets.
Accompanies a manuscript by Simhaa T. T. and B. Sivakumar (in preparation; the citation will be added here).

## The model

- Ionic charge is stored in 3 parallel relaxation branches (time constants about 9 ms, 0.35 s and 2.3 s).
  The gate current is the charging rate plus a leakage term, so charge is conserved exactly.
- Drain current: a Bernards-type conduction term, minus the share of the ionic current that leaves through the drain,
  σ(f₁V_D/0.4), which is exactly 1/2 at V_D = 0.
- The ionic part is driven by V_G − V_D/2, so the model is symmetric under source/drain exchange in DC.
- 22 independent parameters. All have closed 95% profile-likelihood intervals on the training data.

Released as the Verilog-A module `oect_c1s` in [`spice/released/oect_c1s.va`](spice/released/oect_c1s.va), with the
equivalent ngspice subcircuit `oect_c1sk3sN.lib`. On 17 test netlists the ADMS-compiled module matches the subcircuit to
1.4×10⁻¹⁰ (relative), and a second compiler (OpenVAF/VerilogAE) matches ADMS to 2.7×10⁻¹⁰.

## What is in the repository

| Folder | Contents |
|---|---|
| `data/` | `manifest.json` (datasets, DOIs, licences, MD5 sums), `download.py`, `build.py`, the preprocessing scripts and a numeric fingerprint of the processed data used in the paper |
| `code/` | model library (`oect_lib.py`), fitting stages (`stages.py`), analysis, tables and figure scripts, `d5/` for the D5 test |
| `pipelines/` | shell scripts that rerun everything in order; `history/` keeps the scripts as they were run |
| `spice/` | ngspice + ADMS build recipe and patches, released Verilog-A and subcircuit, verification scripts, the OpenVAF check |
| `results/out/` | the outputs behind the paper: metrics CSVs, logs, fitted parameters (`*.pt`), netlists, figures |
| `docs/PROTOCOL_RECORD.md` | the rules for each model revision and each test, written before the runs that applied them, with the outcomes |

No third-party data are stored here. `data/download.py` fetches them from Zenodo.

## Data

| Set | Device | Source (all CC BY 4.0) | Use |
|---|---|---|---|
| D1 | PEDOT:PSS, Zhang & Bisquert 2025 | [10.5281/zenodo.17373839](https://doi.org/10.5281/zenodo.17373839) | training (gate steps, six V_D), transfer curves |
| D1b | PEDOT:PSS, Zhang, Rivera-Sierra & Bisquert 2026 | [10.5281/zenodo.20662417](https://doi.org/10.5281/zenodo.20662417) | planned blind test (Figure S6 pulse trains); not usable: no transistor action visible in the records |
| D2, D4 | p(g3TT-T2); p(g42T-T), PEDOT:PSS, p(gNDI-gT2), Kim et al. 2024 | [10.5281/zenodo.11093664](https://doi.org/10.5281/zenodo.11093664) | small-signal test (D2), other polymers (D4) |
| D3 | P3HT, Bisquert, Ilyassov & Tessler 2024 | [10.5281/zenodo.10987633](https://doi.org/10.5281/zenodo.10987633) | unseen scan rates and V_D |
| D5 | PEDOT:PSS, six channel sizes, Bisquert & Keene 2025 | [10.5281/zenodo.14000203](https://doi.org/10.5281/zenodo.14000203) | channel-geometry and drain-bias test |

## Quick start

Linux, Python 3.13, CPU only. Versions used are in `requirements.txt`.

```bash
pip install -r requirements.txt
bash pipelines/00_data.sh          # download (about 250 MB), check MD5 sums, build data/processed/, compare with the paper's data
```

`00_data.sh` ends with "processed data identical to the data behind the paper" when the build matches.
If Zenodo is not reachable, download the files listed in `data/manifest.json` by hand and run
`python data/download.py --from-dir <folder>`.

### Rebuild the tables and figures without refitting

```bash
bash pipelines/05_use_shipped_results.sh     # copies results/out to out/
bash pipelines/06_fetch_predictions.sh       # stored predictions of every stage (release asset, 119 MB)
bash pipelines/45_spice_rerun.sh             # ngspice runs of the shipped netlists (needs the ngspice package)
bash pipelines/50_tables_figures.sh          # tables in out/*.csv, figures in out/paper_figs_v4/
bash pipelines/40_d5.sh                      # D5 test: refits on one D5 channel (a few minutes)
```

The tables `rev4_k_ablation.csv`, `rev4_item2_summary.csv`, `rev3_baselines_polished.csv` and `rev_multistart_c1nk3.csv`
come out byte-identical to the shipped ones.

### Refit everything

```bash
bash spice/setup_ngspice_adms.sh             # ngspice 42 with ADMS and the model compiled in (Ubuntu 24.04; see the script)
bash pipelines/10_final_model.sh A & bash pipelines/10_final_model.sh B   # final model and its tests
bash pipelines/20_baselines.sh A & bash pipelines/20_baselines.sh B       # closed-form baselines, same protocol
bash pipelines/30_rev3_optimum.sh A & bash pipelines/30_rev3_optimum.sh B # the second optimum (two-optima comparison)
bash pipelines/40_d5.sh
bash pipelines/50_tables_figures.sh
```

Each `stages.py` call writes `out/<stage>/` and a log `out/<stage>.log`. The full set takes many CPU hours (each job uses
one thread). `bash pipelines/01_smoke_test.sh` refits the final model on all of D1 (about 20 s) and compares the parameters with
the shipped ones; with the versions in `requirements.txt` they are identical.

### Use the model in a circuit

Subcircuit (any ngspice): `.include spice/released/oect_c1sk3sN.lib` and `X1 d g s oect_c1sk3sN`.
Verilog-A: `spice/released/oect_c1s.va` (module `oect_c1s`, terminals d g s). Tested with ADMS in ngspice
(`spice/setup_ngspice_adms.sh`, then `.model oectm nmos level=44` and `M1 d g s 0 oectm`) and with the OpenVAF front end
through VerilogAE (`spice/verilogae_check/`). Not tested through ngspice's OSDI interface or in commercial simulators.
Terminal currents are for the D1 device (W = 1 mm, L = 50 µm, 200 nm film); scale the gate charge with W·L·d and the
drain conductance with W·d/L for other sizes.

## Main findings and limits

- The final fit and an earlier fit of the same equations (J = 54.4 and 76.4) fit D1 about equally well but differ a lot
  elsewhere: unseen-step charge error 237% vs 20%, D2 10 Hz drain amplitude R² 0.02 vs 0.74. D1 alone, with one
  gate-step size, does not fix how the slow charge is split between branches.
- The branch-count rule stated in advance picks K = 5, which fails at V_D = 0.4 V; K = 3 is kept, a stated deviation.
- D5: fitted on one channel, the model predicts the drain amplitude of channels 2–8× shorter within 3.5–9%; channels 2–4×
  wider are 19–28% too high; at 6× the training drain bias the transfer sweep fails. Only amplitudes over 1–28 Hz are usable.

Full numbers are in the paper and in `results/out/`.

## Reproducibility notes

- The model, the protocol and the coordinates were revised after earlier results had been seen. Each revision's deciding
  rules are in `docs/PROTOCOL_RECORD.md` and were committed before the runs that applied them; the commit history of this
  repository is the original one (git timestamps are a record, not a proof).
- Scripts in `code/` were moved from a flat working folder into this layout and their paths made relative; nothing else
  in them changed. The logs and netlists in `results/out/` still contain the original absolute paths.
- Stages from the first two revisions (learned models, early baselines) were run before the scripts were kept under
  version control, so their exact command lines are not all recorded. Their outputs are in `results/out/`, and
  `pipelines/history/` holds every script that was kept.
- The ngspice build uses the Debian/Ubuntu source package, whose `+ds` tarball has the third-party Verilog-A models
  removed. `spice/patches/only-ekv-slot.patch` therefore builds only the ADMS "ekv" slot, into which the OECT module is
  compiled. A fresh build with `setup_ngspice_adms.sh` reproduces the shipped verification table exactly.

## Licence

Code and model files: MIT (see `LICENSE`). The datasets belong to their authors and are used under CC BY 4.0; cite the
DOIs above when you use them.
