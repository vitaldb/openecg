"""Per-class rhythm logit bias on the stage-3 patient-held-out POOL val slice (never a bench test set).

Reproduces kd_finetune.py's 5% held-out cluster draw (same seed, same CLU layout incl. vent + extra), runs the
ckpt on those windows, and coordinate-searches additive biases for sinus/avb/afib/bbb that maximise the
MEAN over pool sources of window macro-F1 (sinus/avb/afib/bbb). Vent and paced biases are left as is.

    PYTHONPATH=. python scripts/teacher_bench/rhythm_bias.py --ckpt CKPT --out CKPT_OUT \
        [--pool data/cache/teacher_bench/pool --vent data/cache/rdb_vent.npz \
         --extra data/cache/teacher_bench/holter_train.npz]
"""
import argparse

import numpy as np
import torch

import openecg

SRCS = ["ptbxl_train", "lydus_train", "code15_p0"]
CLS = (0, 1, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="data/cache/teacher_bench/pool")
    ap.add_argument("--vent", default="data/cache/rdb_vent.npz")
    ap.add_argument("--extra", default="data/cache/teacher_bench/holter_train.npz")
    ap.add_argument("--k", type=int, default=250, help="per-sample logits kept per window (evenly spaced)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    CLU, SRC, Y, ACT, W = [], [], [], [], []
    for si, s in enumerate(SRCS):
        z = np.load(f"{a.pool}/{s}.npz")
        CLU.append(z["clu"].astype(np.int64) + si * 10**12); SRC.append(np.full(len(z["y6"]), si))
        Y.append(z["y6"]); ACT.append(np.asarray(z["active"]).astype(int)); W.append(z["windows"])
    nv = len(np.load(a.vent)["signals"]); CLU.append(np.arange(nv) + 99 * 10**12); SRC.append(np.full(nv, 3))
    ex = np.load(a.extra)["clu"].astype(np.int64); CLU.append(ex + 98 * 10**12); SRC.append(np.full(len(ex), 4))
    CLU, SRC = np.concatenate(CLU), np.concatenate(SRC)
    uc = np.unique(CLU); hold = set(rng.choice(uc, max(1, len(uc) // 20), replace=False).tolist())
    is_val = np.array([c in hold for c in CLU]) & (SRC < 3)
    Yp = np.concatenate(Y); ACTp = np.concatenate(ACT); Wp = np.concatenate(W); Sp = SRC[:len(Yp)]
    va = np.where(is_val[:len(Yp)] & np.isin(Yp, CLS))[0]
    print("val windows", len(va), {s: int((Sp[va] == i).sum()) for i, s in enumerate(SRCS)}, flush=True)

    m = openecg.load_codec(a.ckpt, device="cpu").eval()
    LG = np.zeros((len(va), a.k, 6), np.float32)
    with torch.no_grad():
        for i in range(0, len(va), 128):
            ii = va[i:i + 128]
            x = np.stack([openecg.rank_normalize(np.asarray(Wp[j], np.float32)) for j in ii]).astype(np.float32)
            lo = m(torch.from_numpy(x), torch.zeros(len(ii), dtype=torch.long))[2].float().numpy()
            for r, j in enumerate(ii):
                LG[i + r] = lo[r, np.linspace(0, max(ACTp[j], a.k) - 1, a.k).astype(int)]
    y, src = Yp[va], Sp[va]

    def score(b):
        pr = np.array([np.bincount(r, minlength=6).argmax() for r in (LG + b).argmax(-1)])
        out = []
        for si in range(3):
            mk = src == si
            f = [2 * ((pr[mk] == c) & (y[mk] == c)).sum() / max(1, (pr[mk] == c).sum() + (y[mk] == c).sum())
                 for c in CLS if (y[mk] == c).any()]
            out.append(np.mean(f))
        return float(np.mean(out)), out

    b = np.zeros(6, np.float32); best, per = score(b)
    print("bias 0:", round(best, 4), np.round(per, 4), flush=True)
    for _ in range(3):
        for c in (1, 3, 4):
            for d in np.arange(-2, 2.01, 0.25):
                bb = b.copy(); bb[c] = d; s, p = score(bb)
                if s > best + 1e-4:
                    best, per, b = s, p, bb
        print("round:", np.round(b, 2), round(best, 4), np.round(per, 4), flush=True)
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False); ms = dict(blob["model_state"])
    ms["rhythm_sample.bias"] = ms["rhythm_sample.bias"] + torch.from_numpy(b)
    blob["model_state"] = ms; blob["note"] = blob.get("note", "") + f" Rhythm class bias {np.round(b, 2).tolist()} (pool val)."
    torch.save(blob, a.out); print("saved", a.out, "bias", b.tolist())


if __name__ == "__main__":
    main()
