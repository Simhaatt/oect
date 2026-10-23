"""Build data/processed/ from the raw downloads in data/raw/ (run data/download.py first), then check the result against
data/reference_fingerprint.json (the data behind the paper).
usage (from the repository root):  python data/build.py
Steps
  1. unzip the parts of the D1, D1b and D3 archives that are used
  2. data/scripts/preprocess.py  -> traj_meta.csv, traj_data.parquet, transfer_static.parquet, splits.json (D1, D1b, D2)
  3. D3 (P3HT): copy the folders '04 Fig10', '05 Fig11', '06 Fig12' to processed/p3ht/
  4. D4 (Kim et al. Fig. S8, S9, S12, S13): Excel -> processed/chalmers4/*.parquet with short column names
  5. D5 (Bisquert & Keene): code/d5/d5_parse.py -> code/d5/d5_ac.csv, d5_transfer.csv, d5_cstar.csv (checks its own hashes)
"""
import os, subprocess, sys, zipfile
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RAW, PROC, EXT = os.path.join(HERE, "raw"), os.path.join(HERE, "processed"), os.path.join(HERE, "raw", "extracted")
sys.path.insert(0, HERE); from checksums import fingerprint, compare
import json

def unzip(zpath, dst, prefixes):
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if any(m.startswith(p) for p in prefixes): z.extract(m, dst)

# 1. archives
unzip(os.path.join(RAW, "D1", "Dataset.zip"), os.path.join(EXT, "D1"), ["Dataset/"])
unzip(os.path.join(RAW, "D1b", "Dataset.zip"), os.path.join(EXT, "D1b"), ["Dataset/Figure S6/"])
unzip(os.path.join(RAW, "D3", "Dataset.zip"), os.path.join(EXT, "D3"), ["Dataset/04 Fig10/", "Dataset/05 Fig11/", "Dataset/06 Fig12/"])
d2 = os.path.join(EXT, "D2"); os.makedirs(d2, exist_ok=True)
for f in ("Raw_DS.txt", "Raw_GS.txt"):
    if not os.path.exists(os.path.join(d2, f)): os.symlink(os.path.join(RAW, "D2", f), os.path.join(d2, f))

# 2. D1, D1b, D2
subprocess.run([sys.executable, os.path.join(HERE, "scripts", "preprocess.py"), EXT, PROC], check=True)

# 3. D3
import shutil
for g in ("04 Fig10", "05 Fig11", "06 Fig12"):
    dst = os.path.join(PROC, "p3ht", g)
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(os.path.join(EXT, "D3", "Dataset", g), dst)

# 4. D4
cols = ["vdc", "ig", "igdc", "dig", "id", "iddc", "did", "G", "sig", "Cv", "gm", "uc", "mu"]
os.makedirs(os.path.join(PROC, "chalmers4"), exist_ok=True)
for n in ("S08", "S09", "S12", "S13"):
    x = pd.read_excel(os.path.join(RAW, "D2", f"Fig.{n}.xlsx"), sheet_name=0); x.columns = cols
    x.astype(float).to_parquet(os.path.join(PROC, "chalmers4", f"Fig.{n}.parquet"), index=False)

# 5. D5
subprocess.run([sys.executable, os.path.join("d5", "d5_parse.py"), os.path.join(RAW, "D5", "dataset.zip")], check=True, cwd=os.path.join(ROOT, "code"))

# check
bad = compare(json.load(open(os.path.join(HERE, "reference_fingerprint.json"))), fingerprint(PROC))
if bad: print("processed data DIFFER from the reference:\n  " + "\n  ".join(bad[:30])); sys.exit(1)
print("processed data identical to the data behind the paper (reference_fingerprint.json)")
