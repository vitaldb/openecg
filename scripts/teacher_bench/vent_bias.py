"""Pick a vent-logit bias on VAL records (VFDB/NSRDB/AFDB *_VAL) so vent sensitivity matches v6, then save ckpt."""
import sys, numpy as np, torch, wfdb, openecg
from pathlib import Path
from scripts.build_real_multilayer_cache import VFDB_VAL, NSRDB_VAL, AFDB_VAL, WS, IGN, R_VENT, R_SINUS, R_AFIB, FS, _resample_500, _rhythm_per_sample
X, Y = [], []
for sub, rids, d in [("vfdb", VFDB_VAL, None), ("nsrdb", NSRDB_VAL, R_SINUS), ("afdb", AFDB_VAL, None)]:
    for rid in rids:
        rp = f"data/rare_arrhythmia/{sub}/{rid}"
        try: rec = wfdb.rdrecord(rp); ann = wfdb.rdann(rp, "atr")
        except Exception: continue
        fs = int(rec.fs); sig = _resample_500(np.nan_to_num(rec.p_signal[:, 0]).astype(np.float64), fs)
        r = _rhythm_per_sample(ann, FS / fs, len(sig), d)
        if r is None: continue
        cnt = {}
        for w in range(len(sig) // WS):
            seg = sig[w*WS:(w+1)*WS]; rr = r[w*WS:(w+1)*WS]
            if seg.std() < 1e-4 or (rr == IGN).any(): continue
            c = np.bincount(rr, minlength=6); k = int(c.argmax())
            if k in (R_VENT, R_SINUS, R_AFIB) and c[k] >= 0.9*WS and cnt.get(k, 0) < 100:
                cnt[k] = cnt.get(k, 0) + 1; X.append(openecg.rank_normalize(seg.astype(np.float32))); Y.append(k)
X, Y = np.stack(X).astype(np.float32), np.array(Y); print("val n", {k:int((Y==k).sum()) for k in (0,3,5)})
def logits(path):
    m = openecg.load_codec(path, device="cpu").eval(); L = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            L.append(m(torch.from_numpy(X[i:i+128]), torch.zeros(len(X[i:i+128]), dtype=torch.long))[2].float().numpy())
    return np.concatenate(L)
def stats(L, b):
    L = L.copy(); L[..., 5] += b
    pr = np.array([np.bincount(r, minlength=6).argmax() for r in L.argmax(-1)])
    return (pr[Y==5]==5).mean(), (pr[Y!=5]==5).sum()
s_ref, fp_ref = stats(logits("openecg/models/codec_v6.pt"), 0); print("v6 val sens %.3f fp %d" % (s_ref, fp_ref))
for path in sys.argv[1:]:
    L = logits(path); best = None
    for b in np.arange(0, 6.01, 0.25):
        s, fp = stats(L, b)
        if s >= s_ref and fp <= max(fp_ref, 3): best = (b, s, fp); break
    if best is None:
        cands = [(b, *stats(L, b)) for b in np.arange(0, 6.01, 0.25)]; best = max([c for c in cands if c[2] <= max(fp_ref,3)] or cands[:1], key=lambda c: c[1])
    print(Path(path).stem, "bias %.2f val sens %.3f fp %d" % best)
    blob = torch.load(path, map_location="cpu", weights_only=False); ms = dict(blob["model_state"])
    bb = ms["rhythm_sample.bias"].clone(); bb[5] += float(best[0]); ms["rhythm_sample.bias"] = bb; blob["model_state"] = ms
    blob["note"] = blob.get("note", "") + f" | vent logit bias +{best[0]} (VFDB/NSRDB/AFDB val)"
    out = Path(path).with_name(Path(path).stem + "-vb.pt"); torch.save(blob, out); print("saved", out)
