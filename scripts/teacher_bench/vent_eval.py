"""VFDB/NSRDB/AFDB *_TE (held-out) ventricular + AF check: PYTHONPATH=. python scripts/teacher_bench/vent_eval.py CKPT..."""
import sys, numpy as np, torch, wfdb, openecg
from pathlib import Path
from scripts.build_real_multilayer_cache import VFDB_TE, NSRDB_TE, AFDB_TE, WS, IGN, R_VENT, R_SINUS, R_AFIB, FS, _resample_500, _rhythm_per_sample
X, Y = [], []
for sub, rids, d in [("vfdb", VFDB_TE, None), ("nsrdb", NSRDB_TE, R_SINUS), ("afdb", AFDB_TE, None)]:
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
X, Y = np.stack(X).astype(np.float32), np.array(Y); print("n", {k:int((Y==k).sum()) for k in (0,3,5)})
from sklearn.metrics import roc_auc_score
for name in sys.argv[1:]:
    m = openecg.load_codec(name, device="cpu").eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            P.append(torch.softmax(m(torch.from_numpy(X[i:i+128]), torch.zeros(len(X[i:i+128]), dtype=torch.long))[2].float(), -1).mean(1).numpy())
    P = np.concatenate(P); pr = P.argmax(1)
    print("%-22s vent AUROC %.3f  vent sens %.3f  sinus/AF->vent %d  AF AUROC %.3f" % (Path(name).stem, roc_auc_score(Y==5, P[:,5]), (pr[Y==5]==5).mean(), (pr[Y!=5]==5).sum(), roc_auc_score(Y[Y!=5]==3, P[Y!=5,3])))
