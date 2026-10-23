"""Run the ADMS-compiled Verilog-A model in ngspice on the same netlists as the subcircuit and compare.  python spice/va_verify.py <tag> <ngspice binary>   (netlists from out/$SPDIR, default spice3)"""
import os, re, sys, glob, subprocess, json, numpy as np, pandas as pd
tag, NG = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.join(HERE, "..", "out", os.environ.get("SPDIR", "spice3")); WD = os.path.join(HERE, "va_build", f"run_{tag}"); os.makedirs(WD, exist_ok=True)
rows = []
for cir in sorted(glob.glob(os.path.join(SP, f"{tag}_*.cir"))):
    name = os.path.basename(cir)[:-4]
    if "_d2ac" in name: continue
    net = open(cir).read()
    net = net.replace(f".include oect_{tag}.lib\n", ".model oectm nmos level=44\n")
    net = re.sub(rf"X1 (\S+) (\S+) (\S+) oect_{tag}", r"M1 \1 \2 \3 0 oectm", net)
    net = net.replace(f"wrdata {name}.dat", f"wrdata va_{name}.dat").replace(" v(X1.x0)", "")
    p = os.path.join(WD, f"va_{name}.cir"); open(p, "w").write(net)
    r = subprocess.run([NG, "-b", p], capture_output=True, text=True, cwd=WD, timeout=900)
    warn = sum(1 for l in (r.stdout + r.stderr).splitlines() if "rror" in l or "onvergence" in l or "too small" in l)
    try:
        a = np.loadtxt(os.path.join(WD, f"va_{name}.dat")); b = np.loadtxt(os.path.join(SP, f"{name}.dat"))
    except Exception as e:
        rows.append(dict(test=name, ok=False, note=str(e)[:80])); continue
    a = np.atleast_2d(a); b = np.atleast_2d(b); n = min(len(a), len(b))
    nc = min(a.shape[1], b.shape[1]); cols = [c for c in range(1, nc) if not np.allclose(b[:n, c], b[:n, 0])]
    diffs = [float(np.max(np.abs(a[:n, c] - b[:n, c])) / (np.ptp(b[:n, c]) + 1e-30)) for c in cols]
    rows.append(dict(test=name, ok=True, rows_va=len(a), rows_subckt=len(b), max_rel_diff=max(diffs) if diffs else np.nan, warnings=warn))
D = pd.DataFrame(rows); D.to_csv(os.path.join(SP, f"va_verify_{tag}.csv"), index=False); pd.set_option("display.width", 200); print(D.to_string())
