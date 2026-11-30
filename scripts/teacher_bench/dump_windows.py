"""Dump the single-lead bench windows (lead II, 500 Hz, 10 s) once, so teacher models can be scored
on a GPU job without re-implementing the bench loaders. Per-record data: keep it private.

    python scripts/teacher_bench/dump_windows.py --out data/cache/teacher_bench --scratch /tmp/x
writes <out>/<dataset>.npz with windows (N,5000) float32 and active (N,) int.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_singlelead as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args()
    out, scratch = Path(a.out), Path(a.scratch)
    out.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    ds = {"code_test": B.load_code_test()}
    u = B.load_ptbxl_union(scratch)
    ds["ptbxl_fold10"] = B._subset(u, u["fold10"], {})
    ds["ptbxl_id9"] = B._subset(u, u["id9"], {})
    ds["vitaldb"] = B.load_vitaldb()
    ds["hannun2019_test"] = B.load_hannun(scratch)
    ds["lydus"] = B.load_lydus()
    for k, d in ds.items():
        w = d["windows"].astype(np.float32)
        act = np.asarray(d["active"])
        p2p = [np.ptp(w[i, :max(int(act[i]), 1)]) for i in range(0, len(w), max(1, len(w) // 500))]
        np.savez(out / f"{k}.npz", windows=w, active=act)
        print(k, w.shape, "median p2p", float(np.median(p2p)), flush=True)


if __name__ == "__main__":
    main()
