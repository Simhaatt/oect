"""Write a standard-form copy of a stage fitted with a normalised-state compact model (exact, oect_lib.denorm_state).
python convert_stage.py <src stage> <dst stage> "<norm model>" "<standard model>" """
import os, sys, glob, shutil, torch, oect_lib as L
src, dst, nn_, sn = sys.argv[1:5]; S, D = os.path.join(L.OUT_DIR, src), os.path.join(L.OUT_DIR, dst)
os.makedirs(os.path.join(D, "models"), exist_ok=True)
for f in os.listdir(S):
    if os.path.isfile(os.path.join(S, f)): shutil.copy(os.path.join(S, f), D)
tn, ts = nn_.replace(" ", "_"), sn.replace(" ", "_")
for p in glob.glob(os.path.join(S, "models", "*")):
    out = os.path.join(D, "models", os.path.basename(p).replace(tn, ts))
    if p.endswith(".pt") and (tn in os.path.basename(p) or "main_all" in p or "fine-tune" in p or "scratch" in p):
        m = L.MODELS[nn_](); m.load_state_dict(torch.load(p)); s = L.MODELS[sn](); s.load_state_dict(L.denorm_state(m)); torch.save(s.state_dict(), out)
    else: shutil.copy(p, out)
print("converted", src, "->", dst)
