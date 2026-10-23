"""Numeric fingerprints of the processed data (shape, column names, per-column sums), used to check that a fresh build
equals the data behind the paper. File hashes are not used because parquet bytes depend on the library version.
usage:  python data/checksums.py DIR [--write FILE]   (prints the fingerprint; with --write, saves it)"""
import hashlib, json, os, sys, glob
import numpy as np, pandas as pd

def table(df):
    out = {"shape": list(df.shape), "columns": [str(c) for c in df.columns]}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float); out[str(c)] = [float(np.nansum(v)), float(np.nansum(np.abs(v))), int(np.isnan(v).sum())]
        else:
            out[str(c)] = hashlib.sha256("\x1f".join(s.astype(str)).encode()).hexdigest()
    return out

def fingerprint(d):
    fp = {}
    fp["traj_meta.csv"] = table(pd.read_csv(os.path.join(d, "traj_meta.csv")))
    td = pd.read_parquet(os.path.join(d, "traj_data.parquet"))
    fp["traj_data.parquet"] = table(td)
    fp["traj_data.parquet/per_traj"] = {k: [len(g), float(g.t.sum()), float(g.vg.sum()), float(g.vd.sum()), float(g.ig.sum()), float(g.id.sum())] for k, g in td.groupby("traj_id")}
    fp["transfer_static.parquet"] = table(pd.read_parquet(os.path.join(d, "transfer_static.parquet")))
    fp["splits.json"] = json.load(open(os.path.join(d, "splits.json")))
    for f in sorted(glob.glob(os.path.join(d, "chalmers4", "*.parquet"))): fp["chalmers4/" + os.path.basename(f)] = table(pd.read_parquet(f))
    for f in sorted(glob.glob(os.path.join(d, "p3ht", "**", "*"), recursive=True)):
        if os.path.isfile(f): fp["p3ht/" + os.path.relpath(f, os.path.join(d, "p3ht")).replace(os.sep, "/")] = hashlib.md5(open(f, "rb").read()).hexdigest()
    return fp

def compare(a, b, path="", rtol=1e-12):
    """list of differences between two fingerprints"""
    bad = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: bad.append(f"{path}/{k}: missing on one side"); continue
            bad += compare(a[k], b[k], f"{path}/{k}", rtol)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): bad += compare(x, y, f"{path}[{i}]", rtol)
    elif isinstance(a, float) or isinstance(b, float):
        if not np.isclose(a, b, rtol=rtol, atol=0): bad.append(f"{path}: {a!r} vs {b!r}")
    elif a != b: bad.append(f"{path}: {a!r} vs {b!r}")
    return bad

if __name__ == "__main__":
    fp = fingerprint(sys.argv[1])
    if "--write" in sys.argv: json.dump(fp, open(sys.argv[sys.argv.index("--write") + 1], "w"), indent=0)
    else: print(json.dumps(fp)[:2000])
