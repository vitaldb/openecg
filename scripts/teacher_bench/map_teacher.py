"""Map raw teacher outputs onto the bench's 6 rhythm classes and write them where bench_singlelead.py
picks them up as cached predictions (<scratch>/<dataset>__<teacher>.npz with probs (N,6), pred (N,)).

    python scripts/teacher_bench/map_teacher.py --raw-dir R --scratch S --teacher ecgfounder1
Then:  python scripts/bench_singlelead.py --scratch S --models codec_v6 ecgfounder1 ...

Class score = max sigmoid over the teacher labels mapped to that class; sinus = 1 - max(other five).
Window label: the first of paced > ventricular > afib > bbb > avb whose score >= 0.5, else sinus.
"""
import argparse
from pathlib import Path

import numpy as np

CLS = ["sinus", "avb", "paced", "afib", "bbb", "ventricular"]
PRIORITY = [2, 5, 3, 4, 1]

ECGFOUNDER = {  # 1-based line numbers in third_party/ECGFounder/tasks.txt
    "avb": [80, 82, 122, 128, 147, 148],              # 1st deg, prolonged AV cond., CHB, variable, Mobitz I, 2:1
    "paced": [51, 53, 76, 77, 85, 86, 93, 95, 103, 106, 138, 142],
    "afib": [6, 33],                                  # AF, atrial flutter
    "bbb": [12, 19, 21, 63, 66, 104, 140],            # RBBB, IRBBB, LBBB, ILBBB, bifasc., RBBB+LAFB/LPFB
    "ventricular": [96, 99, 134],                     # wide QRS tachy, VT, idioventricular
}
CARMEN17 = {  # indices into carmen_base_mimic17_head.npz names
    "avb": [10, 11], "paced": [16], "afib": [6, 7], "bbb": [12, 13, 14], "ventricular": [4],
}
MAPS = {"ecgfounder1": (ECGFOUNDER, 1), "carmen": (CARMEN17, 0)}


def to6(logits, mapping, base):
    p = 1 / (1 + np.exp(-logits))
    out = np.zeros((len(p), 6), np.float32)
    for k, idx in mapping.items():
        out[:, CLS.index(k)] = p[:, [i - base for i in idx]].max(1)
    out[:, 0] = 1 - out[:, 1:].max(1)
    pred = np.zeros(len(p), np.int64)
    for i in range(len(p)):
        pred[i] = next((c for c in PRIORITY if out[i, c] >= 0.5), 0)
    return out, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--teacher", required=True)
    a = ap.parse_args()
    mapping, base = MAPS["carmen" if a.teacher.startswith("carmen") else a.teacher]
    for f in sorted(Path(a.raw_dir).glob(f"*__{a.teacher}.npz")):
        probs, pred = to6(np.load(f)["logits"], mapping, base)
        np.savez(Path(a.scratch) / f.name, probs=probs, pred=pred)
        print(f.name, np.bincount(pred, minlength=6))


if __name__ == "__main__":
    main()
