# spice

| Path | Contents |
|---|---|
| `released/oect_c1s.va` | the released Verilog-A model, module `oect_c1s`, terminals d g s, final parameters with ranges and units |
| `released/adms_c1sk3sN.va` | the same equations as module `ekv` with a dummy bulk terminal, for the ngspice ADMS slot |
| `released/oect_c1sk3sN.lib`, `oect_c1sk3sN_params.json` | the equivalent ngspice B-source subcircuit and its parameter values |
| `released/va_verify_c1sk3sN.csv` | ADMS model vs subcircuit on 17 netlists: largest relative difference 1.4e-10 |
| `released/ac_symmetry.csv` | AC source/drain exchange test (6.2% max, 0.47% median, all from the leakage path) |
| `setup_ngspice_adms.sh` | builds ngspice 42 (Ubuntu 24.04 source package 42+ds-3build1) with ADMS and the model, into `bin/` |
| `patches/` | two one-line fixes to the ngspice ADMS templates, and `only-ekv-slot.patch` (build only the ADMS "ekv" slot) |
| `rebuild.sh` | rebuild with another `.va` file in the ekv slot |
| `va_verify.py` | rerun the QA netlists in `out/spice3` with the compiled model and compare with the subcircuit |
| `va_build/` | `discipline.h` used for the build, `ekv_original.va` (the slot's original content) |
| `verilogae_check/` | second compiler: VerilogAE 1.0.0 (OpenVAF front end). `python3 verilogae_check.py` -> `verilogae_result.json` |

The two template fixes (needed with ADMS 2.3.7 and the ngspice 42 templates; the build stops without them):
`adms.implicit.xml` gets a default `insource="no"` for every variable (fixes "'insource' bad attribute"), and
`ngspiceMODULEdefs.h.xml` loses `#define $(module)numStates 0`, which clashes with the enum of the same name.

Check of a fresh build: `setup_ngspice_adms.sh` followed by `SPDIR=spice3 python3 spice/va_verify.py c1sk3sN spice/bin/ngspice_c1sk3sN`
(netlists and subcircuit results from `10_final_model.sh B`, or from `pipelines/05_use_shipped_results.sh` and `pipelines/45_spice_rerun.sh`)
reproduced `released/va_verify_c1sk3sN.csv` exactly.

VerilogAE results for the released file: DC grid against ADMS/ngspice 2.7e-10 (I_D) and 4.8e-9 (I_G); 20 000 random
non-equilibrium bias and state points against a NumPy evaluation of the equations 8e-17. The ADMS DC grid used for the
comparison (`va_dcgrid_adms.dat`) was run with reltol 1e-9, vntol 1e-12, abstol 1e-15.
