"""Long-term (Holter) rhythm windows from MIT-BIH AFDB + NSRDB for stage-3 fine-tuning: the training pool is
all resting 12-lead lead II, and fine-tuning on it alone cost the Hannun (ambulatory patch) AF AUROC.

    PYTHONPATH=. python scripts/teacher_bench/build_holter.py --root data/rare_arrhythmia \
        --split train --out data/cache/teacher_bench/holter_train.npz
Uses the codec's own record splits (scripts/build_real_multilayer_cache.py): AFDB_TR/NSRDB_TR for training,
*_VAL for epoch selection; *_TE is never touched. Channel 0, 500 Hz, non-overlapping 10 s windows whose
per-sample rhythm is >= 95 % one class (sinus or afib/flutter), capped per class per record.
Out: signals (N,5000) float16 z-scored, y6 (N,), clu (N,) record id.
"""
import argparse
from pathlib import Path

import numpy as np
import wfdb

from scripts.build_real_multilayer_cache import (AFDB_TR, AFDB_VAL, NSRDB_TR, NSRDB_VAL, IGN, R_AFIB, R_SINUS,
                                                  WS, _resample_500, _rhythm_per_sample, _znorm16, FS)


def windows(root, sub, rids, default, cap, rng):
    S, Y, C = [], [], []
    for rid in rids:
        rp = str(Path(root) / sub / rid)
        try:
            rec = wfdb.rdrecord(rp); ann = wfdb.rdann(rp, "atr")
        except Exception as e:
            print("skip", sub, rid, e); continue
        fs = int(rec.fs)
        sig = _resample_500(np.nan_to_num(rec.p_signal[:, 0]).astype(np.float64), fs)
        rps = _rhythm_per_sample(ann, FS / fs, len(sig), default)
        if rps is None:
            continue
        by = {R_SINUS: [], R_AFIB: []}
        for w in range(len(sig) // WS):
            lo = w * WS; seg = sig[lo:lo + WS]; r = rps[lo:lo + WS]
            if seg.std() < 1e-4 or (r == IGN).any():
                continue
            c = np.bincount(r, minlength=6)
            k = int(c.argmax())
            if k in by and c[k] >= 0.95 * WS:
                by[k].append(lo)
        for k, los in by.items():
            for lo in rng.permutation(los)[:cap]:
                S.append(_znorm16(sig[lo:lo + WS])); Y.append(k); C.append(int(rid))
        print(sub, rid, {k: len(v) for k, v in by.items()}, flush=True)
    return S, Y, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/rare_arrhythmia")
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--cap", type=int, default=0, help="per class per record (default 300 train / 150 val)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cap = a.cap or (300 if a.split == "train" else 150)
    af, ns = (AFDB_TR, NSRDB_TR) if a.split == "train" else (AFDB_VAL, NSRDB_VAL)
    S1, Y1, C1 = windows(a.root, "afdb", af, None, cap, rng)
    S2, Y2, C2 = windows(a.root, "nsrdb", ns, R_SINUS, cap // 2, rng)
    S, Y, C = np.stack(S1 + S2), np.array(Y1 + Y2), np.array(C1 + C2)
    np.savez(a.out, signals=S, y6=Y, clu=C)
    print("saved", a.out, S.shape, "afib", int((Y == R_AFIB).sum()), "sinus", int((Y == R_SINUS).sum()))


if __name__ == "__main__":
    main()
