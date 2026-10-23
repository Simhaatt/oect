"""Download the public datasets listed in manifest.json from Zenodo into data/raw/<set>/ and check their MD5 sums.
usage (from the repository root):  python data/download.py [--only D1,D2] [--from-dir DIR]
--from-dir DIR copies files you already have (same file names, any sub-folder of DIR) instead of downloading."""
import argparse, hashlib, json, os, shutil, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw")
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def find(d, name, want):
    for root, _, files in os.walk(d, followlinks=True):
        for f in files:
            if f.endswith(name) and md5(os.path.join(root, f)) == want: return os.path.join(root, f)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--from-dir", default=None); a = ap.parse_args()
    man = json.load(open(os.path.join(HERE, "manifest.json"))); sets = [s for s in man if not s.startswith("_") and (not a.only or s in a.only.split(","))]
    bad = 0
    for s in sets:
        os.makedirs(os.path.join(RAW, s), exist_ok=True)
        for name, want in man[s]["files"].items():
            dst = os.path.join(RAW, s, name)
            if os.path.exists(dst) and md5(dst) == want: print(f"{s}/{name}: present, MD5 ok"); continue
            if a.from_dir:
                src = find(a.from_dir, name, want)
                if src is None: print(f"{s}/{name}: not found in {a.from_dir}"); bad += 1; continue
                shutil.copy(src, dst)
            else:
                url = f"https://zenodo.org/records/{man[s]['record']}/files/{urllib.request.quote(name)}?download=1"
                print(f"{s}/{name}: downloading {url}"); urllib.request.urlretrieve(url, dst)
            ok = md5(dst) == want; bad += not ok; print(f"{s}/{name}: MD5 {'ok' if ok else 'MISMATCH'}")
    sys.exit(1 if bad else 0)
if __name__ == "__main__": main()
