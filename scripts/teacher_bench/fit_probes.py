"""Calibrate teachers with linear probes on their frozen pooled features (trained on the TRAINING pool only),
then write bench-ready predictions for bench_singlelead.py.

    python scripts/teacher_bench/fit_probes.py --pool data/cache/teacher_bench/pool \
        --raw data/cache/teacher_bench/raw --scratch S --teachers ecgfounder1 carmen-base
Writes S/<bench_ds>__<name>.npz (probs (N,6), pred (N,)) for name in {<teacher>-probe, ens-probe}
(ens = features of all given teachers concatenated) and <pool>/probe_<name>.npz (soft labels on the pool
for distillation, out-of-fold so a window never gets a probe that saw its own label).
Probe: standardise -> multinomial logistic over {sinus, avb, paced, afib, bbb}; ventricular = 0.
C picked by patient-grouped 5-fold CV log-loss on the pool.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

CLS5 = [0, 1, 2, 3, 4]                      # sinus avb paced afib bbb (bench 6-class indices)
BENCH = ["code_test", "ptbxl_fold10", "ptbxl_id9", "vitaldb", "hannun2019_test", "lydus"]


def feats(raw, ds, teachers):
    return np.concatenate([np.load(raw / f"{ds}__{t}.npz")["feats"].astype(np.float32) for t in teachers], 1)


def to6(p5):
    out = np.zeros((len(p5), 6), np.float32); out[:, :5] = p5
    return out, out.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--Cs", nargs="*", type=float, default=[0.003, 0.01, 0.03, 0.1])
    ap.add_argument("--skip", nargs="*", default=[], help="probe names to skip, e.g. ecgfounder1-probe")
    ap.add_argument("--bench-only", action="store_true",
                    help="refit at the single --Cs value and only write bench predictions (keeps probe_*.npz)")
    a = ap.parse_args()
    pool, raw, scratch = Path(a.pool), Path(a.raw), Path(a.scratch)
    srcs = sorted(p.stem for p in pool.glob("*.npz") if not p.stem.startswith("probe_"))
    combos = [[t] for t in a.teachers] + ([a.teachers] if len(a.teachers) > 1 else [])
    for ts in combos:
        name = (ts[0] if len(ts) == 1 else "ens") + "-probe"
        if name in a.skip:
            continue
        X, y, g, src = [], [], [], []
        for s in srcs:
            z = np.load(pool / f"{s}.npz")
            X.append(np.concatenate([np.load(pool / "raw" / f"{s}__{t}.npz")["feats"].astype(np.float32)
                                     for t in ts], 1))
            y.append(z["y6"]); g.append(z["clu"] + srcs.index(s) * 10**12); src.append(np.full(len(z["y6"]), s))
        X, y, g, src = np.concatenate(X), np.concatenate(y), np.concatenate(g), np.concatenate(src)
        lab = np.isin(y, CLS5)
        sc = StandardScaler().fit(X[lab]); Xs = sc.transform(X)
        if a.bench_only:
            C = a.Cs[0]
            m = LogisticRegression(C=C, max_iter=3000).fit(Xs[lab], y[lab])
            for ds in BENCH:
                p6, pred = to6(m.predict_proba(sc.transform(feats(raw, ds, ts))))
                np.savez(scratch / f"{ds}__{name}.npz", probs=p6, pred=pred)
            print(name, "bench-only C", C, flush=True)
            continue
        gkf = GroupKFold(5)
        folds = list(gkf.split(Xs[lab], y[lab], g[lab]))
        best = None
        for C in a.Cs:
            oof = np.zeros((lab.sum(), 5))
            for tr, te in folds:
                m = LogisticRegression(C=C, max_iter=2000).fit(Xs[lab][tr], y[lab][tr])
                oof[te] = m.predict_proba(Xs[lab][te])
            ll = -np.mean(np.log(oof[np.arange(len(oof)), y[lab]] + 1e-9))
            print(name, "C", C, "cv logloss", round(ll, 4), flush=True)
            if best is None or ll < best[0]:
                best = (ll, C, oof)
        _, C, oof = best
        m = LogisticRegression(C=C, max_iter=3000).fit(Xs[lab], y[lab])
        soft = m.predict_proba(Xs)                    # unlabelled windows: full-fit probe
        soft[lab] = oof                               # labelled windows: out-of-fold
        np.savez(pool / f"probe_{name}.npz", probs=soft.astype(np.float32), src=src)
        for ds in BENCH:
            p6, pred = to6(m.predict_proba(sc.transform(feats(raw, ds, ts))))
            np.savez(scratch / f"{ds}__{name}.npz", probs=p6, pred=pred)
        print(name, "C*", C, "pool N", len(y), "labelled", int(lab.sum()), flush=True)


if __name__ == "__main__":
    main()
