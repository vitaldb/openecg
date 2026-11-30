"""Build the labelled TRAINING pool for teacher probes / distillation (never the bench test sets).

    python scripts/teacher_bench/build_pool.py --out data/cache/teacher_bench/pool --scratch S [--code15-parts 0]
writes <out>/<src>.npz: windows (N,5000) float16 lead II @500 Hz, active (N,), y6 (N,) 6-class rhythm
(-1 = no single rhythm label), yB (N,) AF yes/no, clu (N,) patient id.
Sources
  ptbxl_train   PTB-XL ecg_id%10 in 0..7 AND strat_fold != 10 (disjoint from both bench PTB-XL splits;
                ecg_id%10==8 is the repo's val split, left out too). mV. Labels as the bench (_ptbxl_label).
  lydus_train   data/cache/lydus_rhythm_train.npz (patient-disjoint from lydus test). Per-record z-scored.
  code15_pN     CODE-15% exams_partN.hdf5 (patients differ from CODE-test). Labels as the bench CODE-test rule.
"""
import argparse
import ast
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_singlelead as B  # noqa: E402

WS = 5000


def ptbxl_train(scratch):
    import pandas as pd
    import wfdb
    df = pd.read_csv(B.PTBXL_CSV)
    df = df[(df.ecg_id % 10 <= 7) & (df.strat_fold != 10)].reset_index(drop=True)
    z = zipfile.ZipFile(B.PTBXL_ZIP)
    N = len(df); W = np.zeros((N, WS), np.float16); ok = np.zeros(N, bool)
    td = Path(tempfile.mkdtemp(dir=scratch, prefix="ptbxl_tr_"))
    for i, rel in enumerate(df.filename_hr):
        stem = td / Path(rel).name
        try:
            for ext in (".dat", ".hea"):
                stem.with_suffix(ext).write_bytes(z.read(f"{B.PTBXL_ROOT}/{rel}{ext}"))
            rec = wfdb.rdrecord(str(stem))
            s = np.nan_to_num(rec.p_signal[:, rec.sig_name.index("II")])[:WS]
            if s.size == WS and np.std(s) > 1e-4:
                W[i] = s; ok[i] = True
        except Exception:
            pass
        for ext in (".dat", ".hea"):
            stem.with_suffix(ext).unlink(missing_ok=True)
        if i % 2000 == 0:
            print("ptbxl", i, N, flush=True)
    codes = [ast.literal_eval(c) for c in df.scp_codes]
    y6 = np.array([B._ptbxl_label(c, False) for c in codes])
    yB = np.array([int(("AFIB" in c) or ("AFLT" in c)) for c in codes])
    clu = df.patient_id.astype(np.int64).to_numpy()
    return dict(windows=W[ok], active=np.full(ok.sum(), WS), y6=y6[ok], yB=yB[ok], clu=clu[ok])


def lydus_train():
    z = np.load(B.REPO / "data/cache/lydus_rhythm_train.npz", mmap_mode="r")
    y6 = np.asarray(z["rhythm"][:, 0]).astype(int)
    return dict(windows=np.asarray(z["signals"]).astype(np.float16), active=np.full(len(y6), WS),
                y6=y6, yB=(y6 == B.R_AFIB).astype(int), clu=np.asarray(z["hid"]).astype(np.int64))


def code15(part, scratch):
    import h5py
    import pandas as pd
    import scipy.signal as ss
    root = Path("/mnt/tank/data/datasets/ECG/code15")
    meta = pd.read_csv(root / "exams.csv").set_index("exam_id")
    h5 = Path(scratch) / f"exams_part{part}.hdf5"
    if not h5.exists():
        with zipfile.ZipFile(root / f"exams_part{part}.zip") as zf:
            zf.extract(f"exams_part{part}.hdf5", scratch)
    with h5py.File(h5, "r") as f:
        ids = f["exam_id"][:]
        keep = np.where(np.isin(ids, meta.index.values))[0]
        trac = f["tracings"][:, :, 1]                    # lead DII (N,4096) @400 Hz
    N = len(keep); W = np.zeros((N, WS), np.float16); act = np.zeros(N, int)
    for j, i in enumerate(keep):
        s = trac[i].astype(np.float64)
        nz = np.where(np.abs(s) > 1e-7)[0]
        if len(nz):
            seg = ss.resample_poly(s[nz[0]:nz[-1] + 1], 5, 4)   # 400 -> 500 Hz
            n = min(len(seg), WS); W[j, :n] = seg[:n]; act[j] = n
    m = meta.loc[ids[keep]]
    avb = m["1dAVb"].values.astype(bool)
    bbb = (m.RBBB.values | m.LBBB.values).astype(bool)
    af = m.AF.values.astype(bool)
    npos = avb.astype(int) + bbb + af
    y6 = np.where(npos >= 2, -1, np.where(avb, B.R_AVB, np.where(bbb, B.R_BBB,
                  np.where(af, B.R_AFIB, B.R_SINUS))))
    good = act >= 500
    h5.unlink()
    return dict(windows=W[good], active=act[good], y6=y6[good], yB=af[good].astype(int),
                clu=m.patient_id.values.astype(np.int64)[good])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--sources", nargs="*", default=["ptbxl_train", "lydus_train", "code15"])
    ap.add_argument("--code15-parts", nargs="*", type=int, default=[0])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = []
    if "ptbxl_train" in a.sources:
        todo.append(("ptbxl_train", lambda: ptbxl_train(a.scratch)))
    if "lydus_train" in a.sources:
        todo.append(("lydus_train", lydus_train))
    if "code15" in a.sources:
        todo += [(f"code15_p{p}", (lambda p=p: code15(p, a.scratch))) for p in a.code15_parts]
    for name, fn in todo:
        if (out / f"{name}.npz").exists():
            continue
        d = fn()
        np.savez(out / f"{name}.npz", **d)
        y = d["y6"]
        print(name, d["windows"].shape, {B.CLS[c]: int((y == c).sum()) for c in range(6)},
              "unlab", int((y < 0).sum()), "AF", int(d["yB"].sum()),
              "median p2p", float(np.median(np.ptp(d["windows"][::50].astype(np.float32), 1))), flush=True)


if __name__ == "__main__":
    main()
