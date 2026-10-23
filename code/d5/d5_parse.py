"""D5: Bisquert & Keene, Adv. Sci. 12, 2410393 (2025), doi 10.1002/advs.202410393; data Zenodo 10.5281/zenodo.14000203 (CC BY 4.0).
PEDOT:PSS (PH1000 + 6% EG + 1% GOPS), d = 224 +- 10 nm, 100 mM NaCl, Ag/AgCl gate, Keysight B2902A, gate AC amplitude 25 mV.

Reads the three measured-data workbooks from dataset.zip and writes
  d5/d5_ac.csv        device, L_um, W_um, Vd, f, |i_d|, |i_g| (uA) and the tabulated real/imaginary parts
  d5/d5_transfer.csv  transfer sweeps (V_G, I_D in mA, I_G in uA, time)
  d5/d5_cstar.csv     C* versus V_G as tabulated
The workbook cells are read straight from the sheet XML and rounded to 5 significant digits, exactly as in the analysis
that produced the reported numbers; the SHA-256 of the three output tables is checked at the end.
usage (from code/):  python d5/d5_parse.py ../data/raw/D5/dataset.zip"""
import io, sys, zipfile, hashlib, xml.etree.ElementTree as ET, numpy as np, pandas as pd
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REF_SHA = {"d5/d5_ac.csv": "f6f19987bd07bf71546cd5faa74928da836d3cb8cb029de257436951508c24b7",
           "d5/d5_transfer.csv": "7ae95bfe0ef0cbb08b9fb1f46cfda326cd9a8bbe8d110fca94e7584397a54720",
           "d5/d5_cstar.csv": "4d68368b6058bb9df6c107da73c95cc02e276e2f50648e8ed3785a70f22393ed"}

def _js_str(y):
    """String of a float as JavaScript prints it (shortest round-trip digits; fixed notation for 1e-7 <= |y| < 1e21)"""
    if y == 0: return "0"
    sign = "-" if y < 0 else ""; r = repr(abs(y))
    mant, _, ex = r.partition("e"); ex = int(ex) if ex else 0
    ip, _, fp = mant.partition("."); fp = fp.rstrip("0") if fp != "0" else ""; digits = (ip + fp).lstrip("0")
    n = len(ip.lstrip("0")) + ex if ip.strip("0") else ex - (len(fp) - len(fp.lstrip("0")))   # decimal exponent: value = 0.d1d2... x 10^n
    if not ip.strip("0"): digits = fp.lstrip("0")
    k = len(digits)
    if k <= n <= 21: return sign + digits + "0" * (n - k)
    if 0 < n <= 21: return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0: return sign + "0." + "0" * (-n) + digits
    e = n - 1; m = digits[0] + ("." + digits[1:] if k > 1 else "")
    return sign + m + "e" + ("+" if e > 0 else "-") + str(abs(e))

def _num(v):
    """JavaScript  +parseFloat(v).toPrecision(5)  rendered as a string (the transformation used in the analysis)"""
    try: x = float(v)
    except ValueError: return v
    if v.strip() == "" or any(c.isalpha() for c in v.replace("E", "").replace("e", "")): return v
    return _js_str(float(f"{x:.5g}"))

def sheets(xlsx_bytes):
    z = zipfile.ZipFile(io.BytesIO(xlsx_bytes)); ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = ["".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS)]
    out = []
    for k, nm in zip(sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")), names):
        rows = []
        for r in ET.fromstring(z.read(k)).iter("{%s}row" % NS["m"]):
            cells = {}
            for c in r.findall("m:c", NS):
                col = "".join(ch for ch in c.get("r") if ch.isalpha()); v = c.find("m:v", NS); val = v.text if v is not None and v.text is not None else ""
                if c.get("t") == "s" and val != "": val = ss[int(val)]
                cells[col] = val
            rows.append(cells)
        out.append((nm, rows))
    return out

def to_csv(rows):
    cols = sorted({k for r in rows for k, v in r.items() if v != ""}, key=lambda a: (len(a), a))
    return "\n".join([",".join(cols)] + [",".join(_num(r.get(c, "")) if r.get(c, "") != "" else "" for c in cols) for r in rows])

def dump(zpath):
    z = zipfile.ZipFile(zpath); parts = []
    for label, fn in (("fig11", "dataset/fig 11 Vd.XLS.xlsx"), ("fig12", "dataset/fig 12 L W.xlsx"), ("fig3", "dataset/fig 3 transfer curves.XLS.xlsx")):
        for nm, rows in sheets(z.read(fn)): parts.append(f"## {label} | {nm}\n" + to_csv(rows))
    return "\n".join(parts)

if __name__ == "__main__":
    zpath = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/D5/dataset.zip"
    txt = dump(zpath)
    blk = {b.split("\n", 1)[0].strip(): b.split("\n", 1)[1] for b in txt.split("## ") if b}
    rows = []
    def add(dev, L, W, vd, c):
        for k in range(len(c)): rows.append(dict(device=dev, L_um=L, W_um=W, Vd=vd, f=c[k, 1], mod_id=c[k, 2], id_re=c[k, 4], id_im=c[k, 3], mod_ig=c[k, 5], ig_re=c[k, 6], ig_im=c[k, 7]))
    for key, vd in (("fig11 | Vd =.1", 0.1), ("fig11 | Vd 0.6", 0.6)):
        add("L800W100", 800, 100, vd, pd.read_csv(io.StringIO(blk[key]), header=None, skiprows=2).astype(float).values[:, :8])
    d = pd.read_csv(io.StringIO(blk["fig12 | Sheet1"]), header=None, skiprows=2).astype(float).values
    # seven 8-column blocks. Header cells: "V100 L100_W100", "100 100 200", "100 100 400", "100 100 800", "600 800 100",
    # "V 100 L200 W100", "V100 L400 W100" (V_D in mV, then L and W). Block 4 is labelled "100 100 800" but its drain data
    # are identical to the Fig. 11 data of the 800 x 100 um channel at 0.1 V, so it is that channel (with a 5 % different
    # copy of the gate data); blocks 2 and 3 are W = 200 and 400 um (legend of their Fig. 12 and the size of |i_d|).
    labs = [("L100W100", 100, 100, 0.1), ("L100W200", 100, 200, 0.1), ("L100W400", 100, 400, 0.1), ("L800W100_fig12", 800, 100, 0.1), ("L800W100_fig12", 800, 100, 0.6), ("L200W100", 200, 100, 0.1), ("L400W100", 400, 100, 0.1)]
    for b, (dev, L, W, vd) in enumerate(labs): add(dev, L, W, vd, d[:, 8 * b: 8 * b + 8])
    A = pd.DataFrame(rows); A.to_csv("d5/d5_ac.csv", index=False)
    t = pd.read_csv(io.StringIO(blk["fig3 | fig 3"]), header=None, skiprows=3)
    T = pd.DataFrame(dict(Vg=t[0].astype(float), Id_01_mA=t[1].astype(float), gm_01=t[2].astype(float), Id_06_mA=t[4].astype(float), gm_06=t[5].astype(float), t_s=t[7].astype(float), Ig_01=t[9].astype(float), Ig_06=t[11].astype(float)))
    T.to_csv("d5/d5_transfer.csv", index=False)
    C = t[[14, 15]].dropna(); C.columns = ["Vg", "Cstar_F_cm3"]; C.to_csv("d5/d5_cstar.csv", index=False)
    print("wrote d5/d5_ac.csv (%d rows), d5/d5_transfer.csv (%d rows), d5/d5_cstar.csv" % (len(A), len(T)))
    for f, h in REF_SHA.items():
        got = hashlib.sha256(open(f, "rb").read()).hexdigest(); print(f, "OK (identical to the analysis input)" if got == h else "DIFFERS from the analysis input")
