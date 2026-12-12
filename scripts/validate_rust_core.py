"""Accuracy and parity of the Rust core (openecg._core) — rerun on every core-v* tag.

Sections (each prints a table):
  1. MIT-BIH, 48 records: NumPy reference vs Rust exact vs Rust fast — Se / PPV / F1,
     identical R peaks and QRS widths, time.
  2. MIT-BIH streaming (QrsStream) vs whole-record and 40 s / 3 s segments.
  3. NSTDB 118/119 at 24…−6 dB (noisy minutes only): streaming, without and with the
     per-beat SQI threshold, the artefact flag and (when built with it) the codec check.
  4. is_afib on the private Lydus / CODE-test bench windows (skipped when not present).
  5. Inputs without any ECG (NSTDB noise, white noise, square wave, calibration pulse, flat):
     beats per minute before and after the quality flags.

Data: MIT-BIH via ``openecg.mitdb`` (downloads from PhysioNet); NSTDB is downloaded to
``~/.cache/openecg/nstdb`` (override with OPENECG_NSTDB_DIR).

Usage:
    python scripts/validate_rust_core.py [--sections 1 2 3 4]
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from openecg import mitdb, qrs  # noqa: E402
from openecg.mitdb import BEAT_SYMBOLS  # noqa: E402

core = qrs._core
if core is None:
    sys.exit("openecg._core is not built; see rust/README.md")

TOL_MS = 100.0
NSTDB_URL = "https://physionet.org/files/nstdb/1.0.0/"
NSTDB_DIR = Path(os.environ.get("OPENECG_NSTDB_DIR", Path.home() / ".cache/openecg/nstdb"))
SNRS = ["24", "18", "12", "06", "00", "_6"]


def f64b(x) -> bytes:
    return np.ascontiguousarray(x, "<f8").tobytes()


def match(gt: np.ndarray, det: np.ndarray, tol: int) -> int:
    """Greedy one-to-one matching within ±tol samples (AAMI EC57 style)."""
    gt, det = np.sort(gt), np.sort(det)
    used = np.zeros(det.size, bool)
    j0 = tp = 0
    for g in gt:
        while j0 < det.size and det[j0] < g - tol:
            j0 += 1
        j = j0
        while j < det.size and det[j] <= g + tol:
            if not used[j]:
                used[j] = True
                tp += 1
                break
            j += 1
    return tp


class Score:
    def __init__(self):
        self.tp = self.gt = self.det = 0
        self.t = 0.0

    def add(self, gt, det, tol, dt=0.0):
        self.tp += match(gt, det, tol)
        self.gt += len(gt)
        self.det += len(det)
        self.t += dt

    def row(self) -> str:
        se, ppv = self.tp / max(1, self.gt), self.tp / max(1, self.det)
        f1 = 2 * se * ppv / max(1e-12, se + ppv)
        return f"Se {se:.4f}  PPV {ppv:.4f}  F1 {f1:.4f}  time {self.t:.1f}s"


def stream(sig, fs, **kw):
    s = core.QrsStream(float(fs), **kw)
    step = int(fs)
    out = []
    for i in range(0, len(sig), step):
        out += s.push(f64b(sig[i:i + step]))
    out += s.flush()
    a = np.asarray(out, dtype=float).reshape(len(out), -1) if out else np.zeros((0, 10))
    return a[:, 0].astype(np.int64), a[:, 4], a[:, 7] > 0   # r, sqi, is_artifact (incl. codec when on)


HAS_CODEC = hasattr(core, "codec_qrs_prob")
CODEC = dict(codec_sqi=core.CODEC_SQI) if HAS_CODEC else None
HAS_BATCH = hasattr(core, "CODEC_BATCH_S")
BATCH = dict(codec_batch_s=core.CODEC_BATCH_S) if HAS_BATCH else None


def segments(sig, fs, interval=40, overlap=3):
    """openvital's former ecg_qrs_detector: 40 s windows every 37 s, overlap beats dropped."""
    n, L, S = len(sig), int(interval * fs), int((interval - overlap) * fs)
    out = []
    for t0 in range(0, n, S):
        r = core.detect_qrs(f64b(sig[t0:t0 + L]), float(fs), fast=True) or []
        out += [t0 + p for p in r if t0 == 0 or p >= int(overlap * fs)]
        if t0 + L >= n:
            break
    return np.asarray(sorted(out), np.int64)


def section1():
    print("\n## 1. MIT-BIH 48 records, lead 0: NumPy reference vs Rust")
    res = {k: Score() for k in ("numpy", "rust", "rust fast")}
    same_pk = same_w = 0
    rids = mitdb.all_record_ids()
    for rid in rids:
        rec = mitdb.load_record(rid)
        sig, fs = rec["signal"][:, 0].astype(np.float64), rec["fs"]
        gt = mitdb.load_qrs_peaks(rid)
        tol = int(round(TOL_MS * fs / 1000))
        out = {}
        for k in res:
            t0 = time.perf_counter()
            if k == "numpy":
                qrs._core = None
                try:
                    d = qrs.detect_qrs(sig, fs)
                finally:
                    qrs._core = core
            else:
                d = np.asarray(core.detect_qrs(f64b(sig), float(fs), fast=(k == "rust fast")) or [], np.int64)
            res[k].add(gt, d, tol, time.perf_counter() - t0)
            out[k] = d
        same_pk += np.array_equal(out["numpy"], out["rust"]) and np.array_equal(out["numpy"], out["rust fast"])
        qrs._core = None
        try:
            wn = qrs.measure_qrs_widths(sig, fs, out["numpy"], return_boundaries=True)
        finally:
            qrs._core = core
        wr = qrs.measure_qrs_widths(sig, fs, out["numpy"], return_boundaries=True)
        same_w += all(np.array_equal(a, b) for a, b in zip(wn, wr))
    for k, s in res.items():
        print(f"  {k:10s} {s.row()}")
    print(f"  identical R peaks (numpy = rust = fast): {same_pk}/{len(rids)} records; "
          f"identical widths and boundaries: {same_w}/{len(rids)}")


def section2():
    print("\n## 2. MIT-BIH streaming (fast detector)")
    res = collections.defaultdict(Score)
    secs = 0.0
    for rid in mitdb.all_record_ids():
        rec = mitdb.load_record(rid)
        sig, fs = rec["signal"][:, 0].astype(np.float64), rec["fs"]
        gt = mitdb.load_qrs_peaks(rid)
        tol = int(round(TOL_MS * fs / 1000))
        secs += sig.size / fs
        fns = {
            "whole record": lambda: np.asarray(core.detect_qrs(f64b(sig), float(fs), fast=True) or [], np.int64),
            "segments 40/3 s": lambda: segments(sig, fs),
            "stream ctx 10 s": lambda: stream(sig, fs)[0],
            "stream, sqi & !artifact": lambda: (lambda r: r[0][(r[1] >= core.SQI_THRESHOLD) & ~r[2]])(stream(sig, fs)),
            **({"  + codec (gate 0.95)": lambda: (lambda r: r[0][(r[1] >= core.SQI_THRESHOLD) & ~r[2]])(stream(sig, fs, **CODEC))} if HAS_CODEC else {}),
            **({"  + codec batch 4 s": lambda: (lambda r: r[0][(r[1] >= core.SQI_THRESHOLD) & ~r[2]])(stream(sig, fs, **BATCH))} if HAS_BATCH else {}),
            "stream ctx 5 s": lambda: stream(sig, fs, context_s=5.0, lookahead_s=1.0)[0],
        }
        for k, fn in fns.items():
            t0 = time.perf_counter()
            d = fn()
            res[k].add(gt, d, tol, time.perf_counter() - t0)
    for k, s in res.items():
        print(f"  {k:24s} {s.row()}  ({s.t / secs * 1e3:.3f} ms CPU per s of ECG)")


def nstdb_record(name: str) -> Path:
    NSTDB_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("hea", "dat", "atr"):
        f = NSTDB_DIR / f"{name}.{ext}"
        if not f.exists():
            urllib.request.urlretrieve(NSTDB_URL + f.name, f)
    return NSTDB_DIR / name


def section3():
    import wfdb
    thr = core.SQI_THRESHOLD
    print(f"\n## 3. NSTDB 118/119 (electrode motion), noisy minutes only: stream ctx 10 s — all beats | SQI >= {thr} | SQI and not artifact"
          + (" | + codec (gate 0.95)" if HAS_CODEC else "") + (" | + codec batch 4 s" if HAS_BATCH else ""))
    for snr in SNRS:
        a, b, c, e, f = Score(), Score(), Score(), Score(), Score()
        for base in ("118", "119"):
            path = nstdb_record(f"{base}e{snr}")
            r = wfdb.rdrecord(str(path))
            ann = wfdb.rdann(str(path), "atr")
            fs, sig = r.fs, r.p_signal[:, 0]
            t = np.arange(sig.size) / fs
            noisy = (t >= 300) & (((t - 300) // 120) % 2 == 0)   # 2 min on / 2 min off after 5 min
            gt = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in BEAT_SYMBOLS])
            gt = gt[noisy[gt]]
            pk, sq, art = stream(sig, fs)
            inn = noisy[np.clip(pk, 0, sig.size - 1)]
            tol = int(round(TOL_MS * fs / 1000))
            a.add(gt, pk[inn], tol)
            b.add(gt, pk[inn & (sq >= thr)], tol)
            c.add(gt, pk[inn & (sq >= thr) & ~art], tol)
            if HAS_CODEC:
                pk2, sq2, art2 = stream(sig, fs, **CODEC)
                inn2 = noisy[np.clip(pk2, 0, sig.size - 1)]
                e.add(gt, pk2[inn2 & (sq2 >= thr) & ~art2], tol)
            if HAS_BATCH:
                pk3, sq3, art3 = stream(sig, fs, **BATCH)
                inn3 = noisy[np.clip(pk3, 0, sig.size - 1)]
                f.add(gt, pk3[inn3 & (sq3 >= thr) & ~art3], tol)
        print(f"  {snr.replace('_', '-'):>3} dB  {a.row()[:-12]}| {b.row()[:-12]}| {c.row()[:-12]}" + (f"| {e.row()[:-12]}" if HAS_CODEC else "")
              + (f"| {f.row()[:-12]}" if HAS_BATCH else ""))


def section5():
    import wfdb
    fs = 360
    print("\n## 5. Input without ECG, 180 s: beats per minute — all | SQI ok | not artifact | both" + (" | + codec" if HAS_CODEC else "") + (" | + codec batch" if HAS_BATCH else ""))
    t = np.arange(180 * fs) / fs
    rng = np.random.default_rng(0)
    inputs = {f"NSTDB {k}": wfdb.rdrecord(str(_nstdb_noise(k))).p_signal[:180 * fs, 0] for k in ("em", "ma", "bw")}
    inputs.update({"white noise": rng.standard_normal(t.size), "square wave 1 Hz": np.sign(np.sin(2 * np.pi * t)),
                   "calibration pulse 1 Hz": ((t % 1) < 0.2).astype(float), "flat + 1e-3 noise": 1e-3 * rng.standard_normal(t.size)})
    for name, x in inputs.items():
        pk, sq, art = stream(x, fs)
        ok = sq >= core.SQI_THRESHOLD
        line = f"  {name:24s} {len(pk) / 3:5.1f} | {ok.sum() / 3:5.1f} | {(~art).sum() / 3:5.1f} | {(ok & ~art).sum() / 3:5.1f}"
        if HAS_CODEC:
            _, sq2, art2 = stream(x, fs, **CODEC)
            line += f" | {((sq2 >= core.SQI_THRESHOLD) & ~art2).sum() / 3:5.1f}"
        if HAS_BATCH:
            _, sq3, art3 = stream(x, fs, **BATCH)
            line += f" | {((sq3 >= core.SQI_THRESHOLD) & ~art3).sum() / 3:5.1f}"
        print(line)


def _nstdb_noise(name: str) -> Path:
    NSTDB_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("hea", "dat"):
        f = NSTDB_DIR / f"{name}.{ext}"
        if not f.exists():
            urllib.request.urlretrieve(NSTDB_URL + f.name, f)
    return NSTDB_DIR / name


def section4():
    bs = REPO / "data/cache/teacher_bench/bench_scratch"
    if not bs.exists():
        print("\n## 4. is_afib on Lydus / CODE-test: skipped (private bench data not present)")
        return
    import bench_singlelead as B
    from openecg import afib
    print("\n## 4. is_afib, AFib vs all other labels (NumPy reference = Rust exact = Rust fast?)")
    for name, load in (("code_test", B.load_code_test), ("lydus", B.load_lydus)):
        d = load()
        y = np.load(bs / f"{name}__labels.npz")["yA"]
        W = [np.asarray(w[:int(a)], np.float64) for w, a in zip(d["windows"], d["active"])]
        preds = {}
        for k in ("numpy", "rust", "rust fast"):
            if k == "numpy":
                qrs._core = None
            try:
                if k == "rust fast":
                    preds[k] = np.array([core.afib_score(f64b(w), 500.0, fast=True)["is_afib"] for w in W])
                else:
                    preds[k] = np.array([afib.afib_score(w, 500)["is_afib"] for w in W])
            finally:
                qrs._core = core
        m = y >= 0
        p = preds["rust"]
        se = p[(y == 3) & m].mean()
        sp = 1 - p[(y != 3) & m].mean()
        agree = int((preds["numpy"] == p).sum()), int((preds["rust fast"] == p).sum())
        print(f"  {name:10s} n={len(W)}  Se {se:.3f}  Sp {sp:.4f}  agree numpy {agree[0]}/{len(W)}, fast {agree[1]}/{len(W)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    for s in args.sections:
        {1: section1, 2: section2, 3: section3, 4: section4, 5: section5}[s]()
