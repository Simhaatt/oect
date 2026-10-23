"""Item 11: second Verilog-A compiler. The released model (oect_c1s.va, with two (*retrieve*) output variables added) is compiled
with VerilogAE 1.0.0 (OpenVAF front end and code generator) and its terminal currents are compared with
 (1) the ADMS-compiled model run in ngspice 42 on the 5525-point DC grid (internal nodes at equilibrium; reltol 1e-9, abstol 1e-15), and
 (2) a direct NumPy evaluation of the published equations at 20 000 random bias and state points (non-equilibrium states,
     so the charging current is non-zero).
usage: python3 verilogae_check.py   (files expected next to this script)"""
import json, numpy as np, verilogae
m = verilogae.load("oect_c1s_retrieve.va")
P = json.load(open("params.json"))                # parameter values as in the released file
fd, fg = m.functions["Id_out"], m.functions["Ig_out"]
def ev(f, vgs, vds, x):
    v = {"br_gs": vgs, "br_ds": vds}
    for i in range(x.shape[1]): v[f"br_x{i}"] = x[:, i]
    v = {k: v[k] for k in f.voltages}
    pars = {k: P[k] for k in f.parameters}
    return np.asarray(f.eval(temperature=300.0, voltages=v, **pars))
K = len([k for k in P if k.startswith("A") and k[1:].isdigit()])
def ref(vgs, vds, x):
    u = (vgs - P["VGC"]) / P["VGR"] - P["ALPHA"] * vds / P["VGR"]
    se = np.stack([P[f"B{i}"] + P[f"A{i}"] / (1 + np.exp(-(u - P[f"V{i}"]) / P[f"W{i}"])) for i in range(K)], 1)
    kr = np.stack([np.exp(-(P[f"C{i}"] + P[f"D{i}"] * u)) for i in range(K)], 1)
    G = P["G0"] + sum(P[f"G1_{i}"] * x[:, i] for i in range(K)); ich = sum(P[f"CAP{i}"] * (se[:, i] - x[:, i]) * kr[:, i] for i in range(K))
    f = P["FS"] / (1 + np.exp(-(P["F0"] + P["F1"] * vds / P["VDR"])))
    ig = P["IG0"] * (ich + P["L0"] + P["L1"] * u)
    idd = P["ID0"] * ((vds / P["VD0"]) * G - f * (ich + P.get("LSH", 0.0) * (P["L0"] + P["L1"] * u)))
    return idd, ig, se
out = {}
# (1) DC grid against ngspice + ADMS (columns: vg, i(Vd), vg, i(Vg); outer loop V_D from -0.6 to 0.6 in 0.05 V steps)
g = np.loadtxt("va_dcgrid_adms.dat"); vg = g[:, 0]; nvg = len(np.unique(np.round(vg, 6)))
vd = np.repeat(np.round(np.arange(-0.6, 0.6001, 0.05), 4), nvg)[: len(vg)]
_, _, se = ref(vg, vd, np.zeros((len(vg), K)))
idv, igv = ev(fd, vg, vd, se), ev(fg, vg, vd, se)
id_adms, ig_adms = -g[:, 1], -g[:, 3]
out["dc_grid_points"] = int(len(vg))
out["dc_grid_max_rel_diff_ID"] = float(np.abs(idv - id_adms).max() / np.ptp(id_adms))
out["dc_grid_max_rel_diff_IG"] = float(np.abs(igv - ig_adms).max() / np.ptp(ig_adms))
# (2) random non-equilibrium points against the equations
rng = np.random.default_rng(0); n = 20000
vgs = rng.uniform(-0.3, 0.8, n); vds = rng.uniform(-0.6, 0.6, n); x = rng.uniform(-0.5, 1.5, (n, K))
i_d, i_g, _ = ref(vgs, vds, x); a, b = ev(fd, vgs, vds, x), ev(fg, vgs, vds, x)
out["random_points"] = n
out["random_max_rel_diff_ID"] = float(np.abs(a - i_d).max() / np.ptp(i_d)); out["random_max_rel_diff_IG"] = float(np.abs(b - i_g).max() / np.ptp(i_g))
out["verilogae_version"] = getattr(verilogae, "__version__", "1.0.0")
json.dump(out, open("verilogae_result.json", "w"), indent=1); print(json.dumps(out, indent=1))
