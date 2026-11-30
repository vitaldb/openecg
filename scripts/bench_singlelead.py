"""Single-lead (lead II) rhythm benchmark — aggregate metrics with bootstrap CIs.

Self-contained: uses only the public ``openecg`` API (``load_codec``,
``rank_normalize``, ``encode`` for a self-check, ``is_afib``) plus dataset
loading. Writes AGGREGATES ONLY to ``--out-dir``; every per-record value
(probabilities, predictions, labels, cluster ids) lives in ``--scratch``.

Tasks
-----
A  4-class rhythm (sinus / avb / afib / bbb), one-vs-rest per class
   (AUROC, F1, sensitivity, specificity) + macro-F1. paced / ventricular gold
   is excluded. Models: codec_v6, codec_v5.
B  AF detection (binary). codec_v6 (and v5) afib probability -> AUROC +
   argmax operating point; ``openecg.is_afib`` rule -> sens / spec / F1.

Scores
------
The codec emits per-sample 6-class rhythm logits ``(T, 6)``. ``openecg.encode``
only returns the per-sample argmax, so this script loads the same model via
``openecg.load_codec`` and replicates ``LayeredPredictor._forward`` exactly
(``openecg.rank_normalize`` on the window -> model) but keeps the softmax.
  * window label  = mode of the per-sample 6-class argmax   (== encode().rhythm)
  * class score   = mean per-sample softmax probability of that class
A self-check asserts the batched argmax equals ``openecg.encode(...).rhythm``.

Datasets (lead II, 500 Hz, 10 s = 5000 samples)
  code_test     CODE-test gold standard (827 exams, 400 Hz -> 500 Hz)
  ptbxl_fold10  PTB-XL strat_fold == 10, records500
  ptbxl_id9     PTB-XL ecg_id % 10 == 9 (the repo's own never-trained split)
  vitaldb       VitalDB Arrhythmia DB 1.0.0, non-overlapping 10 s windows
  lydus         lydus patient-disjoint rhythm test cache (in-house)

    python scripts/bench_singlelead.py --scratch /tmp/bench_scratch
    python scripts/bench_singlelead.py --scratch X --render-only   # re-render metrics.md

Environment: needs torch (CPU is fine), numpy, scipy, h5py, wfdb, pandas.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import openecg  # noqa: E402

FS, WS = 500, 5000
CLS = ["sinus", "avb", "paced", "afib", "bbb", "ventricular"]
R_SINUS, R_AVB, R_PACED, R_AFIB, R_BBB, R_VENT = range(6)
TASK_A = [R_SINUS, R_AVB, R_AFIB, R_BBB]

MODELS = {
    "codec_v6": REPO / "openecg/models/codec_v6.pt",
    "codec_v5": REPO / "openecg/models/codec_v5.pt",
}
# extra checkpoints for experiments: OPENECG_BENCH_CKPTS="name=repo/relative/path.pt,..."
for _kv in filter(None, os.environ.get("OPENECG_BENCH_CKPTS", "").split(",")):
    _k, _v = _kv.split("=", 1)
    MODELS[_k] = REPO / _v
DATA = Path("/mnt/tank/data/datasets/ECG")
CODE_ZIP = DATA / "code_test/data.zip"
PTBXL_ZIP = DATA / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
PTBXL_ROOT = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PTBXL_CSV = REPO / "data/ptbxl/ptbxl_database.csv"
VDB_ROOT = REPO / "physionet.org/files/vitaldb-arrhythmia/1.0.0"
VDB_CACHE = REPO / "data/vitaldb-cache"
VDB_OFFSETS = REPO / "out/sweep_vitaldb_offsets.json"
LYDUS_NPZ = REPO / "data/cache/lydus_rhythm_test.npz"

THRESHOLD_RULE_ARGMAX = ("argmax: window label = mode of per-sample 6-class rhythm "
                         "argmax; positive iff label == class")


# =========================================================================
# model scoring
# =========================================================================
class Scorer:
    def __init__(self, ckpt: Path):
        import torch
        self.torch = torch
        self.model = openecg.load_codec(str(ckpt), device="cpu")
        self.model.eval()
        self._checked = False

    def score(self, windows: np.ndarray, active: np.ndarray, bs: int = 64):
        """windows (N,5000) raw float; active (N,) number of valid leading
        samples. Returns probs (N,6) mean softmax over active region and
        pred (N,) mode of per-sample argmax over active region."""
        torch = self.torch
        N = len(windows)
        probs = np.zeros((N, 6), np.float32)
        pred = np.zeros(N, np.int64)
        for s in range(0, N, bs):
            w = windows[s:s + bs]
            x = np.stack([openecg.rank_normalize(np.asarray(r, np.float32)) for r in w])
            x = torch.from_numpy(x.astype(np.float32))
            with torch.no_grad():
                out = self.model(x, torch.zeros(len(w), dtype=torch.long))
            rh = out[3] if len(out) == 4 else out[2]               # (B,T,6)
            p = torch.softmax(rh.float(), -1).numpy()
            am = rh.argmax(-1).numpy()
            if not self._checked:                                   # API self-check
                ref = openecg.encode(np.asarray(w[0], np.float32), fs=FS,
                                     model=self.model).rhythm
                assert np.array_equal(ref, am[0].astype(np.uint8)), \
                    "batched argmax != openecg.encode().rhythm"
                self._checked = True
            for j in range(len(w)):
                n = int(active[s + j])
                probs[s + j] = p[j, :n].mean(0)
                pred[s + j] = int(np.bincount(am[j, :n], minlength=6).argmax())
        return probs, pred


# =========================================================================
# dataset loaders -> dict(windows, active, meta...)
#   Each loader returns per-record arrays; labels are stored per task:
#     yA   : int class in TASK_A or -1 (excluded from task A)
#     yB   : 1/0 AF or -1 (excluded from task B)
#     clu  : bootstrap cluster id
#     sig_for_rule : list of 1-D arrays (unpadded) for is_afib
# =========================================================================
def load_code_test():
    import h5py
    import scipy.signal as ss
    z = zipfile.ZipFile(CODE_ZIP)
    with h5py.File(io.BytesIO(z.read("data/ecg_tracings.hdf5")), "r") as f:
        trac = f["tracings"][:, :, 1]                     # lead DII, (827,4096)
    gs = list(csv.reader(z.read("data/annotations/gold_standard.csv")
                         .decode("utf-8").splitlines()))
    col = {c: i for i, c in enumerate(gs[0])}
    lab = np.array([[int(x) for x in r] for r in gs[1:]], int)
    N = len(lab)
    W = np.zeros((N, WS), np.float32); act = np.zeros(N, int)
    yA = np.full(N, -1); yB = np.full(N, -1); rule_sig = []
    excl = defaultdict(int)
    for i in range(N):
        s = trac[i].astype(np.float64)
        nz = np.where(np.abs(s) > 1e-7)[0]
        if len(nz):
            seg = ss.resample_poly(s[nz[0]:nz[-1] + 1], 5, 4)   # 400 -> 500 Hz
            n = min(len(seg), WS); W[i, :n] = seg[:n]; act[i] = n
        rule_sig.append(W[i, :act[i]].copy())
        if act[i] < 500:
            excl["<1 s active signal"] += 1
            continue
        r = lab[i]
        yB[i] = int(r[col["AF"]] == 1)
        pos = [c for c, v in ((R_AVB, r[col["1dAVb"]]),
                              (R_BBB, r[col["RBBB"]] or r[col["LBBB"]]),
                              (R_AFIB, r[col["AF"]])) if v]
        if len(pos) >= 2:
            excl["task A: multi-positive {1dAVb,RBBB|LBBB,AF}"] += 1
        else:
            yA[i] = pos[0] if pos else R_SINUS
    return dict(windows=W, active=act, yA=yA, yB=yB, clu=np.arange(N),
                rule_sig=rule_sig, excl=dict(excl), n_total=N,
                cluster_unit="exam (one exam per patient)")


# PTB-XL label mapping: eval_ptbxl_rhythm.py -> build_real_multilayer_cache_v2
# ._PTBXL_MAP, extended with AV block (absent there) because task A needs avb.
_PTBXL_MAP = {"AFIB": R_AFIB, "AFLT": R_AFIB,
              "CLBBB": R_BBB, "CRBBB": R_BBB, "LBBB": R_BBB, "RBBB": R_BBB,
              "ILBBB": R_BBB, "IRBBB": R_BBB,
              "PACE": R_PACED, "SR": R_SINUS,
              "1AVB": R_AVB, "2AVB": R_AVB, "3AVB": R_AVB}       # avb: added here
_INCOMPLETE_BBB = {"ILBBB", "IRBBB"}


def _ptbxl_label(codes: dict, complete_bbb_only: bool):
    cls = {_PTBXL_MAP[c] for c in codes if c in _PTBXL_MAP}
    if complete_bbb_only:
        bbb_codes = {c for c in codes if _PTBXL_MAP.get(c) == R_BBB}
        if bbb_codes and bbb_codes <= _INCOMPLETE_BBB:
            return -1                                   # incomplete-only: excluded
    if R_PACED in cls:
        return -1                                       # paced gold excluded
    abn = [c for c in (R_AVB, R_AFIB, R_BBB) if c in cls]
    if len(abn) >= 2:
        return -1                                       # multi-positive: excluded
    if len(abn) == 1:
        return abn[0]
    return R_SINUS if R_SINUS in cls else -1            # no SR / no mapped rhythm


def load_ptbxl_union(scratch: Path):
    """Read the union of fold10 and id9 records once; return per-record data
    plus both selection masks."""
    import pandas as pd
    import wfdb
    df = pd.read_csv(PTBXL_CSV)
    df = df[(df.strat_fold == 10) | (df.ecg_id % 10 == 9)].reset_index(drop=True)
    z = zipfile.ZipFile(PTBXL_ZIP)
    N = len(df)
    W = np.zeros((N, WS), np.float32); ok = np.zeros(N, bool)
    td = Path(tempfile.mkdtemp(dir=scratch, prefix="ptbxl_"))
    for i, rel in enumerate(df.filename_hr):
        base = f"{PTBXL_ROOT}/{rel}"
        stem = td / Path(rel).name
        try:
            for ext in (".dat", ".hea"):
                stem.with_suffix(ext).write_bytes(z.read(base + ext))
            rec = wfdb.rdrecord(str(stem))
            s = rec.p_signal[:, rec.sig_name.index("II")].astype(np.float64)
            s = np.nan_to_num(s)[:WS]
            if s.size == WS and np.std(s) > 1e-4:
                W[i] = s; ok[i] = True
        except Exception:
            pass
        for ext in (".dat", ".hea"):
            stem.with_suffix(ext).unlink(missing_ok=True)
    codes = [ast.literal_eval(c) for c in df.scp_codes]
    yA = np.array([_ptbxl_label(c, False) for c in codes])
    yA_c = np.array([_ptbxl_label(c, True) for c in codes])
    yB = np.array([int(("AFIB" in c) or ("AFLT" in c)) for c in codes])
    yA[~ok] = -1; yA_c[~ok] = -1; yB[~ok] = -1
    return dict(windows=W, active=np.full(N, WS), yA=yA, yA_complete=yA_c, yB=yB,
                clu=df.patient_id.astype(np.int64).to_numpy(),
                rule_sig=[W[i] for i in range(N)],
                fold10=(df.strat_fold == 10).to_numpy(),
                id9=(df.ecg_id % 10 == 9).to_numpy(),
                n_unreadable=int((~ok).sum()))


def _subset(d: dict, mask: np.ndarray, extra: dict) -> dict:
    out = {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v)
           for k, v in d.items() if k not in ("rule_sig", "fold10", "id9")}
    out["rule_sig"] = [s for s, m in zip(d["rule_sig"], mask) if m]
    out.update(extra)
    return out


VDB_EXCLUDE_LABELS = {"Noise", "Unclassifiable", "NA", ""}


def load_vitaldb():
    meta = {}
    with open(VDB_ROOT / "metadata.csv", newline="") as f:
        for r in csv.DictReader(f):
            meta[int(r["case_id"])] = (float(r["analysis_start_time_sec"]),
                                       float(r["analysis_end_time_sec"]))
    offsets = {}
    if VDB_OFFSETS.exists():
        for r in json.load(open(VDB_OFFSETS)):
            if r.get("f1_corrected", 0) >= 0.8:     # trust only well-aligned fits
                offsets[int(r["case_id"])] = r["best_offset_ms"] / 1000.0
    Ws, yB, clu = [], [], []
    excl = defaultdict(int); labels_kept = defaultdict(int)
    n_cases = 0; n_off = 0; missing = 0
    for cid, (t0, t1) in sorted(meta.items()):
        p = VDB_CACHE / f"case_{cid}.npy"
        if not p.exists():
            missing += 1; continue
        sig = np.load(p, mmap_mode="r")
        off = offsets.get(cid, 0.0); n_off += cid in offsets
        rows = list(csv.DictReader(open(VDB_ROOT / "Annotation_Files"
                                        / f"Annotation_file_{cid}.csv", newline="")))
        t = np.array([float(r["time_second"]) for r in rows])
        lab = np.array([(r.get("rhythm_label") or "").strip() for r in rows])
        badbeat = np.array([str(r.get("bad_signal_quality", "")).lower() == "true"
                            for r in rows])
        # Start/End bad-quality interval pairs (validate_vitaldb_arrhythmia.py)
        starts, bad_iv = {}, []
        for r in rows:
            b = (r.get("bad_signal_quality_label") or "").strip()
            if b.startswith("Start"):
                starts[b[5:]] = float(r["time_second"])
            elif b.startswith("End") and b[3:] in starts:
                bad_iv.append((starts.pop(b[3:]), float(r["time_second"])))
        n_cases += 1
        k = 0
        while True:
            a = t0 + 10.0 * k; b = a + 10.0; k += 1      # annotation time base
            if b > t1:
                break
            lo = int(round((a + off) * FS))              # waveform index
            if lo < 0 or lo + WS > len(sig):
                excl["outside waveform"] += 1; continue
            if any(a < hi and b > l0 for l0, hi in bad_iv):
                excl["overlaps bad-quality interval"] += 1; continue
            m = (t >= a) & (t < b)
            if badbeat[m].any():
                excl["contains bad-quality beat"] += 1; continue
            ll = lab[m]; ll = ll[ll != ""]
            if len(ll) == 0:
                excl["no labelled beats"] += 1; continue
            u, c = np.unique(ll, return_counts=True)
            top = u[c.argmax()]
            if c.max() / len(ll) < 0.60:
                excl["mixed rhythm (<60% majority)"] += 1; continue
            if top in VDB_EXCLUDE_LABELS:
                excl[f"majority label {top}"] += 1; continue
            seg = np.asarray(sig[lo:lo + WS], np.float64)
            if not np.isfinite(seg).all() or np.ptp(seg) < 1e-6:
                excl["flat / non-finite"] += 1; continue
            Ws.append(seg.astype(np.float32)); yB.append(int(top == "AFIB/AFL"))
            clu.append(cid); labels_kept[top] += 1
    W = np.stack(Ws); N = len(W)
    return dict(windows=W, active=np.full(N, WS), yA=np.full(N, -1),
                yB=np.array(yB), clu=np.array(clu), rule_sig=list(W),
                excl=dict(excl), n_total=N, labels_kept=dict(labels_kept),
                n_cases=n_cases, n_cases_offset=n_off, n_cases_missing=missing,
                cluster_unit="case (surgical recording)")


HANNUN_ZIP = DATA / "ng2017.zip"
# Hannun et al. 2019 (Nat Med) cardiologist test set -> codec rhythm ids.
# -2 = other mapped rhythm (dropped from task A), -3 = NOISE, -4 = no majority
_HANNUN_MAP = {"NSR": R_SINUS, "AFIB": R_AFIB, "AFL": R_AFIB,
               "WENCKEBACH": R_AVB, "AVB_TYPE2": R_AVB, "VT": R_VENT, "IVR": R_VENT}
H_OTHER, H_NOISE, H_NOMAJ = -2, -3, -4
HANNUN_FS, HANNUN_N = 200, 6000                       # 30 s @ 200 Hz per record
HANNUN_REVS = [f"rev{i}" for i in range(6)]


def _hannun_window_labels(ep_json: Path):
    """3 window labels (10 s each) from an episodes json: the rhythm covering
    >50% of the window's samples (episodes are 1-based inclusive)."""
    j = json.load(open(ep_json))
    lab = np.full(HANNUN_N, "", object)
    for e in j["episodes"]:
        lab[max(0, e["onset"] - 1):min(HANNUN_N, e["offset"])] = e["rhythm_name"]
    out, names = [], []
    for w in range(3):
        seg = lab[w * 2000:(w + 1) * 2000]
        u, c = np.unique(seg[seg != ""], return_counts=True)
        if len(u) == 0 or c.max() <= 1000:
            out.append(H_NOMAJ); names.append(None); continue
        nm = str(u[c.argmax()])
        names.append(nm)
        out.append(H_NOISE if nm == "NOISE" else _HANNUN_MAP.get(nm, H_OTHER))
    return out, names, j.get("reviewer_id")


def load_hannun(scratch: Path):
    import scipy.signal as ss
    ext = scratch / "ng2017_extract"
    if not (ext / "ng2017").exists():
        ext.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(HANNUN_ZIP).extractall(ext)
    root = ext / "ng2017"
    zip_names = zipfile.ZipFile(HANNUN_ZIP).namelist()
    lic = [n for n in zip_names if not (n.endswith(".ecg") or n.endswith(".json")
                                        or n.endswith("/"))]
    recs = sorted(p.stem for p in root.glob("*.ecg"))
    W, cons, revs, clu, rule_sig, cons_names = [], [], [], [], [], []
    overlap = 0
    for ri, r in enumerate(recs):
        s = np.fromfile(root / f"{r}.ecg", dtype="<i2").astype(np.float64)
        assert s.size == HANNUN_N, (r, s.size)
        s5 = ss.resample_poly(s, 5, 2)                 # 200 -> 500 Hz, 15000 samples
        grp = list(root.glob(f"{r}_grp*.episodes.json"))
        assert len(grp) == 1, r
        cl, nm, committee = _hannun_window_labels(grp[0])
        rv = []
        for k in HANNUN_REVS:
            lab_k, _, rid = _hannun_window_labels(root / f"{r}_{k}.episodes.json")
            rv.append(lab_k)
            overlap += int(rid in (committee or []))
        for w in range(3):
            seg = s5[w * WS:(w + 1) * WS].astype(np.float32)
            W.append(seg); rule_sig.append(seg); clu.append(ri)
            cons.append(cl[w]); cons_names.append(nm[w])
            revs.append([rv[k][w] for k in range(6)])
    cons = np.array(cons); revs = np.array(revs)       # (N,), (N,6)
    N = len(cons)
    yA = np.where(np.isin(cons, TASK_A), cons, -1)
    yA_v = np.where(np.isin(cons, TASK_A + [R_VENT]), cons, -1)
    yB = np.where(np.isin(cons, [H_NOISE, H_NOMAJ]), -1, (cons == R_AFIB).astype(int))
    nm_arr = np.array([n or "" for n in cons_names])
    excl = {"task A: no >50% majority rhythm": int((cons == H_NOMAJ).sum()),
            "task A: NOISE": int((cons == H_NOISE).sum()),
            "task A: ventricular (VT/IVR; scored in :incl_ventricular)":
                int((cons == R_VENT).sum())}
    for n in sorted(set(nm_arr[cons == H_OTHER])):
        excl[f"task A: {n}"] = int((nm_arr == n).sum())
    excl["task B: NOISE or no majority"] = int(np.isin(cons, [H_NOISE, H_NOMAJ]).sum())
    return dict(windows=np.stack(W), active=np.full(N, WS), yA=yA, yA_vent=yA_v,
                yB=yB, clu=np.array(clu), rule_sig=rule_sig, reviewers=revs,
                n_total=N, n_records=len(recs), excl=excl,
                committee_reviewer_overlap=overlap, extra_zip_files=lic,
                labels_kept={str(k): int(v) for k, v in zip(*np.unique(nm_arr, return_counts=True))},
                cluster_unit="record (one 30 s record per patient; 3 windows each)")


def load_lydus():
    if not LYDUS_NPZ.exists():
        return None
    z = np.load(LYDUS_NPZ)
    W = z["signals"].astype(np.float32)                 # z-normed lead II, 500 Hz
    y6 = z["rhythm"][:, 0].astype(int)
    N = len(W)
    yA = np.where(np.isin(y6, TASK_A), y6, -1)
    return dict(windows=W, active=np.full(N, WS), yA=yA, y6=y6,
                yB=(y6 == R_AFIB).astype(int), clu=z["hid"].astype(np.int64),
                rule_sig=list(W), n_total=N,
                excl={"task A: paced gold": int((y6 == R_PACED).sum())},
                cluster_unit="patient (hid)")


# =========================================================================
# metrics + cluster bootstrap
# =========================================================================
def _auc_w(order, gid, ys, w):
    """Weighted AUROC with ties = 0.5; order/gid precomputed from scores."""
    ws = w[order]
    pos = np.bincount(gid, ws * ys); neg = np.bincount(gid, ws * (1 - ys))
    P, Nn = pos.sum(), neg.sum()
    if P <= 0 or Nn <= 0:
        return np.nan
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * Nn))


def _prf(y, p, w):
    tp = (w * (y & p)).sum(); fp = (w * (~y & p)).sum()
    fn = (w * (y & ~p)).sum(); tn = (w * (~y & ~p)).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return f1, sens, spec


def boot_weights(clu, n_boot, seed=0):
    """(n_boot, N) record weights from resampling clusters with replacement."""
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(clu, return_inverse=True)
    K = len(uc)
    C = np.stack([np.bincount(rng.integers(0, K, K), minlength=K)
                  for _ in range(n_boot)]).astype(np.float32)
    return C, inv


def evaluate_binary_set(items, C, inv):
    """items: list of (key, y(bool), pred(bool), score(float|None)).
    Returns {key: {auroc, f1, sens, spec: [pt, lo, hi]}} plus macro-F1 support
    via the raw per-replicate F1 arrays."""
    N = len(inv)
    w1 = np.ones(N)
    res = {}
    for key, y, pr, sc in items:
        pre = None
        if sc is not None:
            order = np.argsort(sc, kind="mergesort")
            ss = sc[order]
            gid = np.concatenate([[0], np.cumsum(ss[1:] != ss[:-1])])
            ys = y[order].astype(float)
            pre = (order, gid, ys)
        pt = dict(zip(("f1", "sens", "spec"), _prf(y, pr, w1)))
        pt["auroc"] = _auc_w(*pre, w1) if pre else None
        reps = defaultdict(list)
        for b in range(C.shape[0]):
            w = C[b][inv]
            f1, se, sp = _prf(y, pr, w)
            reps["f1"].append(f1); reps["sens"].append(se); reps["spec"].append(sp)
            if pre:
                reps["auroc"].append(_auc_w(*pre, w))
        out = {}
        for m in ("auroc", "f1", "sens", "spec"):
            if pt[m] is None:
                out[m] = None; continue
            r = np.asarray(reps[m], float)
            lo, hi = np.nanpercentile(r, [2.5, 97.5])
            out[m] = [round(float(pt[m]), 4), round(float(lo), 4), round(float(hi), 4)]
        out["_f1_reps"] = np.asarray(reps["f1"], float)
        out["_reps"] = {m: np.asarray(reps[m], float) for m in reps}
        out["_pt"] = pt
        out["n"] = int(N); out["n_pos"] = int(y.sum())
        res[key] = out
    return res


HUMAN_RULE = ("cardiologist window label = rhythm covering >50% of the window in that "
              "reviewer's episodes, mapped like the gold")
HUMAN_NOTE = ("individual cardiologist vs committee consensus (no score -> AUROC n/a); "
              "rev slots are filled by different cardiologists per record, never a "
              "member of that record's committee")
AVG_NOTE = ("; avg6 = mean of the 6 rev-slot point estimates, CI = percentile of the "
            "per-replicate mean")


def _average_results(res_list):
    """Average several evaluate_binary_set outputs (same keys, same bootstrap
    weights): point = mean of points, CI from the per-replicate mean."""
    out = {}
    for key in res_list[0]:
        rs = [r[key] for r in res_list]
        o = {"n": rs[0]["n"], "n_pos": rs[0]["n_pos"], "auroc": None}
        reps_all = {}
        for m in ("f1", "sens", "spec"):
            pt = float(np.nanmean([r["_pt"][m] for r in rs]))
            rep = np.nanmean(np.stack([r["_reps"][m] for r in rs]), 0)
            lo, hi = np.nanpercentile(rep, [2.5, 97.5])
            o[m] = [round(pt, 4), round(float(lo), 4), round(float(hi), 4)]
            reps_all[m] = rep
        o["_f1_reps"] = reps_all["f1"]; o["_reps"] = reps_all
        o["_pt"] = {m: o[m][0] for m in ("f1", "sens", "spec")}
        out[key] = o
    return out


def _task_a_rows(model, dlabel, classes, present, absent, res, pred, human=False,
                 avg=False):
    vent = R_VENT in classes
    rows = []
    for c in present:
        r = res[c]
        if human:
            rule, notes = HUMAN_RULE, HUMAN_NOTE + (AVG_NOTE if avg else "")
        else:
            rule = THRESHOLD_RULE_ARGMAX
            notes = ("score = mean per-sample softmax prob of class (6-class softmax); "
                     f"one-vs-rest within the {len(classes)}-class gold set")
        if c == R_VENT:
            notes += "; ventricular rhythm is UNTESTED on hospital data (model card)"
        rows.append(dict(model=model, dataset=dlabel, task="A_4class_rhythm",
                         **{"class": CLS[c]}, n=r["n"], n_pos=r["n_pos"],
                         auroc=r["auroc"], f1=r["f1"], sens=r["sens"], spec=r["spec"],
                         threshold_rule=rule, notes=notes))
    f1s = np.array([res[c]["f1"][0] for c in present])
    reps = np.nanmean(np.stack([res[c]["_f1_reps"] for c in present]), 0)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    note = f"mean of per-class F1 over {len(present)} present classes"
    if absent:
        note += f" (no gold positives for: {', '.join(absent)})"
    if pred is not None and not human:
        off = [R_PACED] if vent else [R_PACED, R_VENT]
        note += (f"; {int(np.isin(pred, off).sum())} windows predicted "
                 f"{'/'.join(CLS[o] for o in off)} count as negatives for every class")
    rows.append(dict(model=model, dataset=dlabel, task="A_4class_rhythm",
                     **{"class": "macro"}, n=int(next(iter(res.values()))["n"]),
                     n_pos=None, auroc=None,
                     f1=[round(float(f1s.mean()), 4), round(float(lo), 4), round(float(hi), 4)],
                     sens=None, spec=None, threshold_rule=HUMAN_RULE if human else
                     THRESHOLD_RULE_ARGMAX, notes=note))
    return rows


# =========================================================================
# main
# =========================================================================
def _cached(path: Path, fn):
    if path.exists():
        z = np.load(path)
        return z["probs"], z["pred"]
    probs, pred = fn()
    np.savez(path, probs=probs, pred=pred)
    return probs, pred


def _rule_preds(path: Path, sigs):
    if path.exists():
        return np.load(path)["isafib"]
    out = np.array([bool(openecg.is_afib(np.asarray(s, np.float64), FS))
                    if len(s) >= FS else False for s in sigs])
    np.savez(path, isafib=out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO / "out/bench_singlelead"))
    ap.add_argument("--scratch", required=True,
                    help="directory for per-record intermediates (never published)")
    ap.add_argument("--datasets", nargs="+",
                    default=["code_test", "ptbxl", "vitaldb", "hannun", "lydus"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render metrics.md from existing metrics.json/run_info.json")
    args = ap.parse_args()
    if args.render_only:
        render_md(Path(args.out_dir))
        return 0

    import torch
    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)
    scorers = {}

    def scorer(m):
        if m not in scorers:
            scorers[m] = Scorer(MODELS[m])
        return scorers[m]

    # ---------------- build datasets ----------------
    dsets, skipped, ds_info = {}, {}, {}
    if "code_test" in args.datasets:
        dsets["code_test"] = load_code_test()
    if "ptbxl" in args.datasets:
        u = load_ptbxl_union(scratch)
        dsets["ptbxl_fold10"] = _subset(u, u["fold10"], dict(
            cluster_unit="patient_id", n_total=int(u["fold10"].sum())))
        dsets["ptbxl_id9"] = _subset(u, u["id9"], dict(
            cluster_unit="patient_id", n_total=int(u["id9"].sum())))
        ds_info["ptbxl_unreadable"] = u["n_unreadable"]
    if "vitaldb" in args.datasets:
        dsets["vitaldb"] = load_vitaldb()
    if "hannun" in args.datasets:
        if HANNUN_ZIP.exists():
            dsets["hannun2019_test"] = load_hannun(scratch)
        else:
            skipped["hannun2019_test"] = f"zip not found: {HANNUN_ZIP}"
    if "lydus" in args.datasets:
        d = load_lydus()
        if d is None:
            skipped["lydus"] = f"cache not found: {LYDUS_NPZ}"
        else:
            dsets["lydus"] = d

    rows, sanity = [], []
    for dname, d in dsets.items():
        t0 = time.time()
        N = len(d["windows"])
        print(f"[{dname}] N={N}", flush=True)
        preds = {}
        for m in args.models:
            preds[m] = _cached(scratch / f"{dname}__{m}.npz",
                               lambda: scorer(m).score(d["windows"], d["active"]))
            print(f"  scored {m} ({time.time() - t0:.0f}s)", flush=True)
        isaf = _rule_preds(scratch / f"{dname}__isafib.npz", d["rule_sig"])
        np.savez(scratch / f"{dname}__labels.npz", yA=d["yA"], yB=d["yB"], clu=d["clu"],
                 **({"reviewers": d["reviewers"]} if "reviewers" in d else {}))

        info = {k: d.get(k) for k in ("n_total", "excl", "cluster_unit", "labels_kept",
                                      "n_cases", "n_cases_offset", "n_cases_missing",
                                      "n_records", "committee_reviewer_overlap",
                                      "extra_zip_files")
                if d.get(k) is not None}
        ds_info[dname] = info

        # ---------------- Task A ----------------
        gold_variants = [("yA", dname, TASK_A)]
        if "yA_complete" in d:
            gold_variants.append(("yA_complete", dname + ":complete_bbb_only", TASK_A))
        if "yA_vent" in d:
            gold_variants.append(("yA_vent", dname + ":incl_ventricular", TASK_A + [R_VENT]))
        for ykey, dlabel, classes in gold_variants:
            mA = d[ykey] >= 0
            if mA.sum() == 0:
                continue
            C, inv = boot_weights(d["clu"][mA], args.n_boot)
            yA = d[ykey][mA]
            present = [c for c in classes if (yA == c).sum() > 0]
            absent = [CLS[c] for c in classes if c not in present]
            info.setdefault("task_A_n", {})[dlabel] = int(mA.sum())
            raters = [(m, preds[m][1][mA], preds[m][0][mA]) for m in args.models]
            if "reviewers" in d:
                raters += [(f"cardiologist_{k}", d["reviewers"][mA, i], None)
                           for i, k in enumerate(HANNUN_REVS)]
            human = []
            for m, pred, probs in raters:
                items = [(c, yA == c, pred == c,
                          probs[:, c].astype(np.float64) if probs is not None else None)
                         for c in present]
                res = evaluate_binary_set(items, C, inv)
                if probs is None:
                    human.append(res)
                rows += _task_a_rows(m, dlabel, classes, present, absent, res, pred,
                                     human=probs is None)
            if human:
                rows += _task_a_rows("cardiologist_avg6", dlabel, classes, present, absent,
                                     _average_results(human), None, human=True, avg=True)

        # ---------------- Task B ----------------
        mB = d["yB"] >= 0
        C, inv = boot_weights(d["clu"][mB], args.n_boot, seed=1)
        yB = d["yB"][mB].astype(bool)
        items = []
        for m in args.models:
            probs, pred = preds[m][0][mB], preds[m][1][mB]
            items.append((m, yB, pred == R_AFIB, probs[:, R_AFIB].astype(np.float64)))
        items.append(("is_afib", yB, isaf[mB].astype(bool), None))
        if "reviewers" in d:
            items += [(f"cardiologist_{k}", yB, d["reviewers"][mB, i] == R_AFIB, None)
                      for i, k in enumerate(HANNUN_REVS)]
        res = evaluate_binary_set(items, C, inv)
        if "reviewers" in d:
            res["cardiologist_avg6"] = _average_results(
                [{0: res[f"cardiologist_{k}"]} for k in HANNUN_REVS])[0]
        info["task_B_n"] = int(mB.sum())
        for key, r in res.items():
            if key == "is_afib":
                rule = "rule: openecg.is_afib(window, 500) == True (no score)"
                notes = "rule-based RR-irregularity detector, numpy only; AUROC n/a"
            elif key.startswith("cardiologist_"):
                rule = HUMAN_RULE
                notes = HUMAN_NOTE + (AVG_NOTE if key.endswith("avg6") else "")
            else:
                rule = THRESHOLD_RULE_ARGMAX
                notes = "score = mean per-sample softmax prob of afib"
            rows.append(dict(model=key, dataset=dname, task="B_af_detection",
                             **{"class": "afib"}, n=r["n"], n_pos=r["n_pos"],
                             auroc=r["auroc"], f1=r["f1"], sens=r["sens"], spec=r["spec"],
                             threshold_rule=rule, notes=notes))

        # ---------------- sanity: model-card reproduction ----------------
        if dname in ("code_test", "lydus"):
            y6 = d["y6"] if dname == "lydus" else d["yA"]
            mS = y6 >= 0
            for m in args.models:
                pr = preds[m][1][mS]; yt = y6[mS]
                f1s = {}
                for c in range(6):
                    if (yt == c).sum() == 0:
                        continue
                    f1s[CLS[c]] = round(float(_prf(yt == c, pr == c, np.ones(len(yt)))[0]), 4)
                sanity.append(dict(model=m, dataset=dname, n=int(mS.sum()),
                                   per_class_f1=f1s,
                                   macro_f1_present=round(float(np.mean(list(f1s.values()))), 4)))
        print(f"  done {dname} ({time.time() - t0:.0f}s)", flush=True)

    for r in rows:
        for k in list(r):
            if k.startswith("_"):
                r.pop(k)
    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=1))
    (out_dir / "run_info.json").write_text(json.dumps(dict(
        datasets=ds_info, skipped=skipped, sanity_modelcard=sanity,
        n_boot=args.n_boot, models={k: str(v.relative_to(REPO)) for k, v in MODELS.items()
                                    if k in args.models},
        openecg_version=openecg.__version__), indent=1, default=str))
    print(f"wrote {out_dir/'metrics.json'} ({len(rows)} rows)")
    render_md(out_dir)
    return 0


# =========================================================================
# metrics.md
# =========================================================================
def _ci(v, nd=3):
    if v is None:
        return "–"
    return f"{v[0]:.{nd}f} ({v[1]:.{nd}f}–{v[2]:.{nd}f})"


def render_md(out_dir: Path):
    rows = json.loads((out_dir / "metrics.json").read_text())
    info = json.loads((out_dir / "run_info.json").read_text())
    ds = info["datasets"]
    L = ["# Single-lead (lead II) rhythm benchmark — openecg codec",
         "",
         f"openecg {info['openecg_version']} · models: "
         + ", ".join(f"`{k}` ({v})" for k, v in info["models"].items())
         + f" · {info['n_boot']}× cluster bootstrap, 95% percentile CI.",
         "Values are point estimate (95% CI). Aggregates only.", ""]

    order = ["code_test", "ptbxl_fold10", "ptbxl_fold10:complete_bbb_only",
             "ptbxl_id9", "ptbxl_id9:complete_bbb_only", "lydus", "vitaldb",
             "hannun2019_test", "hannun2019_test:incl_ventricular"]
    dsets = [d for d in order if any(r["dataset"] == d for r in rows)]

    L += ["## Task A — 4-class rhythm (sinus / avb / afib / bbb), one-vs-rest", ""]
    for d in dsets:
        A = [r for r in rows if r["dataset"] == d and r["task"] == "A_4class_rhythm"]
        if not A:
            continue
        L += [f"### {d}", "",
              "| model | class | n | n_pos | AUROC | F1 | sens | spec |",
              "|---|---|---|---|---|---|---|---|"]
        for r in A:
            L.append(f"| {r['model']} | {r['class']} | {r['n']} | {r['n_pos'] or ''} | "
                     f"{_ci(r['auroc'])} | {_ci(r['f1'])} | {_ci(r['sens'])} | "
                     f"{_ci(r['spec'])} |")
        L.append("")

    L += ["## Task B — AF detection (binary)", "",
          "| dataset | model | n | n_pos | AUROC | F1 | sens | spec |",
          "|---|---|---|---|---|---|---|---|"]
    for d in dsets:
        for r in rows:
            if r["dataset"] == d and r["task"] == "B_af_detection":
                L.append(f"| {d} | {r['model']} | {r['n']} | {r['n_pos']} | "
                         f"{_ci(r['auroc'])} | {_ci(r['f1'])} | {_ci(r['sens'])} | "
                         f"{_ci(r['spec'])} |")
    L.append("")

    if info.get("sanity_modelcard"):
        L += ["## Sanity check vs model cards (6-class argmax, all present gold classes)", "",
              "| model | dataset | n | per-class F1 | macro-F1 |", "|---|---|---|---|---|"]
        for s in info["sanity_modelcard"]:
            pc = ", ".join(f"{k} {v:.3f}" for k, v in s["per_class_f1"].items())
            L.append(f"| {s['model']} | {s['dataset']} | {s['n']} | {pc} | "
                     f"{s['macro_f1_present']:.3f} |")
        L += ["", "Model-card reference: codec_v6 CODE-test macro 0.767 (AUROC avb 0.994, "
              "afib 0.999, bbb 0.946); codec_v6 lydus-test macro 0.797, codec_v5 0.805 "
              "(both 5-class incl. paced).", ""]

    def n_of(d, k="task_A_n"):
        v = ds.get(d.split(":")[0], {}).get(k)
        if isinstance(v, dict):
            v = v.get(d)
        return v if v is not None else "–"

    v = ds.get("vitaldb", {})
    h = ds.get("hannun2019_test", {})
    L += ["## Methods", "",
          "**Model input and scores.** Lead II, 500 Hz, one 10 s window (5000 samples) per "
          "record. Each window is rank-normalized with `openecg.rank_normalize` and passed "
          "through the codec loaded with `openecg.load_codec` (CPU, fp32 torch checkpoint). "
          "This is the same computation `openecg.encode` performs, and the script asserts "
          "that the per-sample argmax equals `openecg.encode(...).rhythm`. `encode` exposes "
          "only the argmax, so the script keeps the 6-class per-sample softmax. "
          "**Window label** is the mode of the per-sample 6-class argmax. "
          "**Class score** (for AUROC) is the mean per-sample softmax probability of that "
          "class. F1, sensitivity and specificity use the argmax label as the operating "
          "point; a window predicted paced or ventricular counts as negative for every "
          "task-A class. `openecg.is_afib(window, 500)` is a rule with no score, so it "
          "has no AUROC.", "",
          "**Datasets and label mappings.**",
          f"- *CODE-test* (827 exams, 400 Hz, 12-lead; gold_standard.csv): lead DII "
          "trimmed to its non-zero extent, resampled 400→500 Hz (polyphase 5/4) and "
          "zero-padded to 5000 samples. Scores and labels use the active region only. "
          "Mapping: 1dAVb→avb, RBBB/LBBB→bbb, AF→afib, otherwise sinus (SB/ST count as "
          f"sinus). Task A excludes exams positive on two or more of {{avb, bbb, afib}} "
          f"(n={n_of('code_test')}). Task B uses all {n_of('code_test', 'task_B_n')} exams, "
          "AF vs not.",
          "- *PTB-XL* records500 lead II (mV): the first 5000 samples. The mapping follows "
          "`eval_ptbxl_rhythm.py` (via `build_real_multilayer_cache_v2._PTBXL_MAP`): "
          "AFIB/AFLT→afib; CLBBB/CRBBB/ILBBB/IRBBB→bbb; SR→sinus; PACE→paced. It is "
          "extended with 1AVB/2AVB/3AVB→avb, which the repo map lacks. The repo's priority "
          "rule is replaced by the CODE/lydus policy: exclude records with two or more "
          "abnormal axes, records with PACE, and records with no SR and no mapped "
          "abnormality (e.g. SBRAD-only). Scp-code likelihoods are ignored. The "
          "`:complete_bbb_only` variant also drops records whose only BBB code is "
          "incomplete (IRBBB/ILBBB). `ptbxl_fold10` is strat_fold==10 "
          f"(task A n={n_of('ptbxl_fold10')}). `ptbxl_id9` is ecg_id%10==9 "
          f"(n={n_of('ptbxl_id9')}). Task B: AFIB or AFLT vs every other readable record.",
          "- *VitalDB Arrhythmia DB 1.0.0* (482 cases; lead SNUADC/ECG_II waveforms from "
          "the local `data/vitaldb-cache`; no API calls): non-overlapping 10 s windows "
          "over each case's metadata analysis window. Labels follow "
          "`validate_vitaldb_arrhythmia.py`: the majority `rhythm_label` of beats inside "
          "the window must reach ≥60%. Exclusions: windows overlapping a "
          "Start/End bad-quality interval or containing a beat flagged "
          "`bad_signal_quality`, windows with a Noise/Unclassifiable/NA majority, and "
          "flat windows. Positive = AFIB/AFL; negative = every other rhythm (N, SND, "
          "ectopy, SVTA, AVB, VT, …). **Annotation time offset:** the waveform is shifted "
          "per case by the best R-peak alignment offset in "
          "`out/sweep_vitaldb_offsets.json` (±2 s sweep, 25 ms). The shift is applied "
          "only when the corrected QRS F1 is ≥0.8 "
          f"({v.get('n_cases_offset', '–')}/{v.get('n_cases', '–')} cases); otherwise "
          f"the offset is 0. Windows kept: {v.get('n_total', '–')}.",
          f"- *hannun2019_test* (Hannun et al. 2019 Nat Med cardiologist test set, "
          f"`ng2017.zip`; {h.get('n_records', '–')} records × 30 s single-lead Zio patch — "
          "**not** standard lead II — raw little-endian int16 at 200 Hz; the absolute scale is "
          "unknown. The model's rank normalization is scale-invariant, and `is_afib` gave "
          "identical outputs on 40 records at ×1 and ×1/1000 scale). Each record is resampled 200→500 Hz (polyphase 5/2) and split "
          f"into 3 non-overlapping 10 s windows ({h.get('n_total', '–')} windows). "
          "Window gold is the committee-consensus (`_grp*`) rhythm covering >50% of the "
          "window. Mapping: NSR→sinus; AFIB/AFL→afib; WENCKEBACH/AVB_TYPE2→avb; "
          "VT/IVR→ventricular. No bbb gold exists, so the macro is over the classes "
          f"present. Task A n={n_of('hannun2019_test')}, dropping "
          + ", ".join(f"{k.replace('task A: ', '')} {v}" for k, v in h.get('excl', {}).items()
                      if k.startswith('task A'))
          + ". `:incl_ventricular` adds VT/IVR as a 5th gold class "
          f"(n={n_of('hannun2019_test:incl_ventricular')}). **The ventricular rhythm "
          "class is untested on hospital data per the model card; treat it as "
          "exploratory.** Task B: AFIB+AFL vs every other window except NOISE and "
          f"no-majority windows (n={n_of('hannun2019_test', 'task_B_n')}). "
          "**Human reference:** each of the 6 individual-reviewer files (`_rev0`…`_rev5`) "
          "is labelled per window by the same >50% rule and mapping and scored against "
          "the consensus on the same windows and bootstrap replicates (no score, so no "
          "AUROC). The rev slots are filled by different cardiologists per record (9 "
          "cardiologists form 3 committees). On every record, no individual reviewer sits "
          "on that record's committee "
          f"(overlap count {h.get('committee_reviewer_overlap', '–')}). `cardiologist_avg6` "
          "averages the 6 slots; its CI is the percentile of the per-replicate mean. "
          "These are window-level metrics, not the paper's sequence/set-level F1. The "
          "zip contains no license or terms file "
          f"(non-data entries: {h.get('extra_zip_files') or 'none'}).",
          "- *lydus-test* (in-house, de-identified; `data/cache/lydus_rhythm_test.npz` from "
          "`build_lydus_rhythm_cache.py --split test`): a patient-disjoint split by hid "
          "hash (15%) at natural prevalence. Labels come from the cardiologist "
          "over-read. Single-axis records only; multi-axis records were dropped at "
          "cache build. Signals are z-normalized lead II (rank normalization makes "
          "this irrelevant to the model). Task A excludes paced gold "
          f"(n={n_of('lydus')}). Task B: afib vs every other window, including paced.", "",
          "**Bootstrap.** 1000 resamples with replacement of *clusters*, then the metric "
          "is recomputed on the weighted sample (percentile 95% CI; the point estimate "
          "comes from the full sample). Cluster unit: CODE-test = exam (one per "
          "patient); PTB-XL = patient_id; lydus = patient (hid); **VitalDB = case** "
          "(windows are clustered by surgical recording, not resampled independently); "
          "hannun2019_test = record (3 windows each; every record is a distinct patient). "
          "Macro-F1 CIs are the mean of per-class F1 within each replicate.", "",
          "**Leakage caveats.** PTB-XL was in codec_v3's rhythm training (PTB-XL "
          "bbb/paced/afib/sinus, split by ecg_id%10: 9=test, 8=val, else train). "
          "codec_v5 and v6 inherit that backbone. strat_fold is a different partition, "
          "so ~80% of `ptbxl_fold10` records fall in the repo's train hash bucket "
          "(training sampled a per-class-capped subset of that bucket). "
          "`ptbxl_id9` is the repo's never-trained PTB-XL split. VitalDB windows trained "
          "only the beat head (codec_v4–v6, frozen backbone per the model cards); the "
          "rhythm path was not fitted on them. CODE-test, lydus-test and the Hannun "
          "set are held out (the Hannun/iRhythm data is not in any training "
          "source listed in the model cards).", ""]
    if info.get("skipped"):
        L += ["**Skipped:** " + "; ".join(f"{k}: {v}" for k, v in info["skipped"].items()), ""]
    (out_dir / "metrics.md").write_text("\n".join(L))
    print(f"wrote {out_dir/'metrics.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
