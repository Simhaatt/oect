"""Write ngspice subcircuits and Verilog-A for the closed-form compact models C1 and C2 from a trained checkpoint."""
import math, numpy as np

def _sig(x): return f"(1/(1+exp(-({x}))))"
def _sp(x):  # numerically safe softplus for B-sources
    return f"(max(({x}),0)+ln(1+exp(-abs({x}))))"

def params(m, sc):
    P = {k: v.detach().cpu().numpy().astype(float) for k, v in m.state_dict().items()}
    out = dict(kind=m.kind, ns=m.ns, vg_c=sc.vg_c, vg_r=sc.vg_r, vd_r=sc.vd_r, vd_s=float(getattr(sc, "vd_s", 1.0)), id_s=sc.id_s, ig_s=sc.ig_s,
               alpha=float(P["alpha"]), vg_a=float(P["vg_a"]), vg_b=float(P["vg_b"]), f0=float(P["f_logit"]), f1=float(P["f_vd"]),
               leak=P["leak"].tolist(), g0=float(P["g0"]), g1=P["g1"].tolist(), c=P["cm_c"].tolist(), d=P["cm_d"].tolist(),
               f_scale=(sc.ig_s / sc.id_s) if getattr(m, "sym_share", False) else 1.0)
    out["leak_share"] = 1.0 if getattr(m, "sym_term", False) else 0.0   # 1: gate leakage leaves through drain/source like the ionic current
    if getattr(m, "sym_share", False): out["f0"] = 0.0          # physical drain share sigmoid(f1 V_D/VDR), 1/2 at V_D = 0
    if getattr(m, "tied_g", False): out["g1"] = [out["g1"][0] * float(np.exp(c_)) for c_ in P["log_C"]]
    if m.kind == "compact":
        out.update(a=P["cm_a"].tolist(), b=P["cm_b"].tolist(), v=P["cm_v"].tolist(), w=np.exp(P["cm_lw"]).tolist(), C=np.exp(P["log_C"]).tolist())
    else:
        phi = P["q_phi"]; pi = np.exp(phi - phi.max()); pi = pi / pi.sum()
        out.update(qA=P["q_amp"].tolist(), qu0=P["q_u0"].tolist(), qw=np.exp(P["q_lw"]).tolist(), pi=pi.tolist(), qdir=float(getattr(m, "qdir", 1.0)),
                   qlin=float(P["q_lin"]) * float(getattr(m, "use_dl", True)), kdl=float(np.exp(P["log_kdl"])), g2=float(P["g2"]))
    return out

def subckt(p, name):
    ns = p["ns"]; f9 = lambda x: f"({x:.10g})"
    U = f"(((V(g,s)-{f9(p['vg_c'])})/{f9(p['vg_r'])})*{f9(p['vg_a'])}+{f9(p['vg_b'])}-{f9(p['alpha'])}*V(d,s)/{f9(p['vg_r'])})"
    tau = [f"exp({f9(p['c'][i])}+{f9(p['d'][i])}*{U})" for i in range(ns)]
    lines = [f"* {name}: closed-form OECT compact model ({'C1' if p['kind']=='compact' else 'C2'}). Terminals d g s.",
             "* Internal nodes x* hold dimensionless branch charges on 1 F capacitors.", f".subckt {name} d g s"]
    if p["kind"] == "compact":
        V_, W_ = p["v"], p["w"]
        seq = []
        for i in range(ns):
            arg = f"({U}-{f9(V_[i])})/{f9(W_[i])}"
            seq.append(f"({f9(p['b'][i])}+{f9(p['a'][i])}*{_sig(arg)})")
        dsdt = [f"(({seq[i]})-V(x{i}))/({tau[i]})" for i in range(ns)]
        ich = "+".join(f"{f9(p['C'][i])}*{dsdt[i]}" for i in range(ns))
        cond = f"{f9(p['g0'])}+" + "+".join(f"{f9(p['g1'][i])}*V(x{i})" for i in range(ns))
        nodes = ns
    else:
        terms = []
        for j in range(len(p["qA"])):
            arg = f"{f9(p['qdir'])}*({U}-{f9(p['qu0'][j])})/{f9(p['qw'][j])}"
            terms.append(f"{f9(p['qA'][j] * p['qw'][j])}*{_sp(arg)}")
        Q = "+".join(terms)
        lines.append(f"Bq qeq 0 V={Q}")
        seq = [f"({f9(p['pi'][i])}*V(qeq))" for i in range(ns)] + [f"({f9(p['qlin'])}*{U})"]
        tau = tau + [f"{f9(1.0/p['kdl'])}"]
        dsdt = [f"(({seq[i]})-V(x{i}))/({tau[i]})" for i in range(ns + 1)]
        ich = "+".join(dsdt)
        Qs = "(" + "+".join(f"V(x{i})" for i in range(ns)) + ")"
        cond = f"{f9(p['g0'])}+{f9(p['g1'][0])}*{Qs}+{f9(p['g2'])}*{Qs}*{Qs}"
        nodes = ns + 1
    for i in range(nodes): lines += [f"Cx{i} x{i} 0 1", f"Bx{i} 0 x{i} I={dsdt[i]}"]
    ig = f"{f9(p['ig_s'])}*(({ich})+{f9(p['leak'][0])}+{f9(p['leak'][1])}*{U})"
    fx = f"{f9(p.get('f_scale', 1.0))}*" + _sig(f"{f9(p['f0'])}+{f9(p['f1'])}*V(d,s)/{f9(p['vd_r'])}")
    lk = f"+{f9(p.get('leak_share', 0.0))}*({f9(p['leak'][0])}+{f9(p['leak'][1])}*{U})"
    idd = f"{f9(p['id_s'])}*((V(d,s)/{f9(p['vd_s'])})*({cond})-{fx}*(({ich}){lk}))"
    lines += [f"Bg g s I={ig}", f"Bd d s I={idd}", f".ends {name}"]
    return "\n".join(lines) + "\n"

def veriloga(p, name, four_terminal=False):
    """Verilog-A with only additive ddt() terms: the ionic charging current is computed algebraically
    (computed from the state equation), so that it can be multiplied by f(V_D). Accepted by OpenVAF and ADMS."""
    ns = p["ns"]; f9 = lambda x: f"({x:.10g})"
    term = "d, g, s, b" if four_terminal else "d, g, s"
    L = ["// " + name + ": closed-form OECT compact model, transcribed from the trained PyTorch model.", "`include \"discipline.h\"" if four_terminal else "`include \"disciplines.vams\"",
         f"module {name}({term}); inout {term}; electrical {term};"]
    nodes = ns if p["kind"] == "compact" else ns + 1
    L += [f"  electrical {', '.join(f'x{i}' for i in range(nodes))};"]
    if four_terminal: L.append("  parameter integer type = 1 from [-1:1];")
    L += ["  real u, f, Q, qe, G, ich, " + ", ".join(f"se{i}, kr{i}" for i in range(nodes)) + ";", "  analog begin",
          f"    u = ((V(g,s)-{f9(p['vg_c'])})/{f9(p['vg_r'])})*{f9(p['vg_a'])}+{f9(p['vg_b'])}-{f9(p['alpha'])}*V(d,s)/{f9(p['vg_r'])};"]
    if p["kind"] == "compact":
        for i in range(ns):
            L.append(f"    se{i} = {f9(p['b'][i])}+{f9(p['a'][i])}/(1+exp(-(u-{f9(p['v'][i])})/{f9(p['w'][i])}));")
            L.append(f"    kr{i} = exp(-({f9(p['c'][i])}+{f9(p['d'][i])}*u));")
            L.append(f"    I(x{i}) <+ ddt(V(x{i}));")
            L.append(f"    I(x{i}) <+ -(se{i}-V(x{i}))*kr{i};")
        Cs = p["C"]
        L.append(f"    G = {f9(p['g0'])}" + "".join(f" + {f9(p['g1'][i])}*V(x{i})" for i in range(ns)) + ";")
    else:
        L.append("    qe = " + " + ".join(f"{f9(p['qA'][j]*p['qw'][j])}*ln(1+exp({f9(p['qdir'])}*(u-{f9(p['qu0'][j])})/{f9(p['qw'][j])}))" for j in range(len(p["qA"]))) + ";")
        for i in range(ns):
            L.append(f"    kr{i} = exp(-({f9(p['c'][i])}+{f9(p['d'][i])}*u));")
            L.append(f"    I(x{i}) <+ ddt(V(x{i}));")
            L.append(f"    I(x{i}) <+ -({f9(p['pi'][i])}*qe - V(x{i}))*kr{i};")
        L.append(f"    I(x{ns}) <+ ddt(V(x{ns}));")
        L.append(f"    I(x{ns}) <+ -({f9(p['qlin'])}*u - V(x{ns}))*{f9(p['kdl'])};")
        Cs = [1.0] * (ns + 1)
        L.append("    Q = " + " + ".join(f"V(x{i})" for i in range(ns)) + ";")
        L.append(f"    G = {f9(p['g0'])} + {f9(p['g1'][0])}*Q + {f9(p['g2'])}*Q*Q;")
    # charging current from the state equation itself: sum_i C_i ds_i/dt = sum_i C_i k_i (s_eq,i - s_i)  (no ddt needed)
    if p["kind"] == "compact":
        L.append("    ich = " + " + ".join(f"{f9(Cs[i])}*(se{i}-V(x{i}))*kr{i}" for i in range(nodes)) + ";")
    else:
        L.append("    ich = " + " + ".join(f"({f9(p['pi'][i])}*qe-V(x{i}))*kr{i}" for i in range(ns)) + f" + ({f9(p['qlin'])}*u-V(x{ns}))*{f9(p['kdl'])};")
    L.append(f"    f = {f9(p.get('f_scale', 1.0))}/(1+exp(-({f9(p['f0'])}+{f9(p['f1'])}*V(d,s)/{f9(p['vd_r'])})));")
    L.append(f"    I(g,s) <+ {f9(p['ig_s'])}*(ich + {f9(p['leak'][0])} + {f9(p['leak'][1])}*u);")
    L.append(f"    I(d,s) <+ {f9(p['id_s'])}*((V(d,s)/{f9(p['vd_s'])})*G - f*(ich + {f9(p.get('leak_share', 0.0))}*({f9(p['leak'][0])} + {f9(p['leak'][1])}*u)));")
    L += ["  end", "endmodule"]
    return "\n".join(L) + "\n"

def veriloga_release(p, name="oect_c1s", four_terminal=False):
    """Release form of the closed-form model (kind 'compact'): every number is a declared parameter with a range,
    units and description (Verilog-AMS standard attributes); terminals d g s (bulk-free). Same equations as veriloga()."""
    assert p["kind"] == "compact"; ns = p["ns"]; f9 = lambda x: f"{x:.10g}"
    term = "d, g, s, b" if four_terminal else "d, g, s"
    P = []   # (name, value, range, units, desc)
    P += [("VGC", p["vg_c"], "(-inf:inf)", "V", "centre of the gate-voltage normalisation"),
          ("VGR", p["vg_r"], "(0:inf)", "V", "half-range of the gate-voltage normalisation"),
          ("ALPHA", p["alpha"], "[0:1]", "", "drain-voltage weight in u (1/2: source/drain symmetric)"),
          ("VD0", p["vd_s"], "(0:inf)", "V", "drain-voltage scale of the conductance term"),
          ("VDR", p["vd_r"], "(0:inf)", "V", "drain-voltage scale of the drain share f"),
          ("IG0", p["ig_s"], "(0:inf)", "A", "gate-current scale"), ("ID0", p["id_s"], "(0:inf)", "A", "drain-current scale"),
          ("G0", p["g0"], "(-inf:inf)", "", "conductance offset (units of ID0/VD0)"),
          ("FS", p.get("f_scale", 1.0), "(0:inf)", "", "IG0/ID0 for the symmetric drain share (physical share = 1/(1+exp(-F1 V_D/VDR)))"),
          ("LSH", p.get("leak_share", 0.0), "[0:1]", "", "1: gate leakage leaves through drain and source with the same share as the ionic current"),
          ("F0", p["f0"], "(-inf:inf)", "", "logit offset of the drain share (0 for the symmetric model)"), ("F1", p["f1"], "(-inf:inf)", "", "slope of the drain-share logit with V_D/VDR"),
          ("L0", p["leak"][0], "(-inf:inf)", "", "leakage offset (units of IG0)"), ("L1", p["leak"][1], "(-inf:inf)", "", "leakage slope with u (units of IG0)")]
    for i in range(ns):
        P += [(f"A{i}", p["a"][i], "(-inf:inf)", "", f"branch {i}: amplitude of the equilibrium charge"),
              (f"B{i}", p["b"][i], "(-inf:inf)", "", f"branch {i}: offset of the equilibrium charge"),
              (f"V{i}", p["v"][i], "(-inf:inf)", "", f"branch {i}: sigmoid midpoint in u"),
              (f"W{i}", p["w"][i], "(0:inf)", "", f"branch {i}: sigmoid width in u"),
              (f"C{i}", p["c"][i], "(-inf:inf)", "", f"branch {i}: ln(time constant / 1 s) at u = 0"),
              (f"D{i}", p["d"][i], "(-inf:inf)", "", f"branch {i}: slope of ln(time constant) with u"),
              (f"CAP{i}", p["C"][i], "(0:inf)", "", f"branch {i}: charge weight in the gate current"),
              (f"G1_{i}", p["g1"][i], "(-inf:inf)", "", f"branch {i}: conductance slope")]
    L = [f"// {name}: closed-form charge-state OECT compact model (C1s), {ns} relaxation branches.",
         "// u = ((V(g,s) - VGC)/VGR) - ALPHA*V(d,s)/VGR;  ds_i/dt = k_i (s_eq,i - s_i);  s_eq,i = B_i + A_i/(1+exp(-(u-V_i)/W_i));  1/k_i = exp(C_i + D_i u)",
         "// I(g,s) = IG0*(sum CAP_i ds_i/dt + L0 + L1 u);  I(d,s) = ID0*((V(d,s)/VD0)*(G0 + sum G1_i s_i) - f*sum CAP_i ds_i/dt),  f = 1/(1+exp(-(F0 + F1 V(d,s)/VDR)))",
         "`include \"discipline.h\"" if four_terminal else "`include \"disciplines.vams\"",
         f"module {name}({term}); inout {term}; electrical {term};", f"  electrical {', '.join(f'x{i}' for i in range(ns))};"]
    for n, v, rg, un, ds in P:
        L.append(f"  (* desc=\"{ds}\", units=\"{un}\" *) parameter real {n} = {f9(v)} from {rg};")
    L += ["  real u, f, G, ich, " + ", ".join(f"se{i}, kr{i}" for i in range(ns)) + ";", "  analog begin",
          "    u = (V(g,s)-VGC)/VGR - ALPHA*V(d,s)/VGR;"]
    for i in range(ns):
        L += [f"    se{i} = B{i}+A{i}/(1+exp(-(u-V{i})/W{i}));", f"    kr{i} = exp(-(C{i}+D{i}*u));",
              f"    I(x{i}) <+ ddt(V(x{i}));", f"    I(x{i}) <+ -(se{i}-V(x{i}))*kr{i};"]
    L.append("    G = G0" + "".join(f" + G1_{i}*V(x{i})" for i in range(ns)) + ";")
    L.append("    ich = " + " + ".join(f"CAP{i}*(se{i}-V(x{i}))*kr{i}" for i in range(ns)) + ";")
    L += ["    f = FS/(1+exp(-(F0+F1*V(d,s)/VDR)));", "    I(g,s) <+ IG0*(ich + L0 + L1*u);", "    I(d,s) <+ ID0*((V(d,s)/VD0)*G - f*(ich + LSH*(L0 + L1*u)));", "  end", "endmodule"]
    return "\n".join(L) + "\n"
