"""Extract frozen codec backbone features (the input of the per-sample linear rhythm head) so the rhythm head
can be re-fit / distilled on CPU in seconds.

    python scripts/teacher_bench/student_feats.py --ckpt openecg/models/codec_v6.pt --npz POOL_OR_WIN.npz \
        --out OUT.npz [--k 64]
OUT: h (N,k,d) float16 = h_up at k evenly spaced samples inside the active region, plus mean (N,d) over the
whole active region. Preprocessing is the bench's (openecg.rank_normalize on the raw 5000-sample window).
"""
import argparse
import time

import numpy as np
import torch

import openecg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    m = openecg.load_codec(a.ckpt, device="cpu").eval()
    cap = {}
    m.rhythm_sample.register_forward_hook(lambda mod, inp, out: cap.__setitem__("h", inp[0]))
    z = np.load(a.npz)
    W, act = z["windows"], np.asarray(z["active"]).astype(int)
    N = len(W); H = None; t0 = time.time()
    for s in range(0, N, a.bs):
        x = np.stack([openecg.rank_normalize(np.asarray(r, np.float32)) for r in W[s:s + a.bs]])
        with torch.no_grad():
            m(torch.from_numpy(x.astype(np.float32)), torch.zeros(len(x), dtype=torch.long))
        h = cap["h"].numpy()                                     # (B,T,d)
        if H is None:
            H = np.zeros((N, a.k, h.shape[-1]), np.float16)
        for j in range(len(x)):
            n = max(int(act[s + j]), a.k)
            H[s + j] = h[j, np.linspace(0, n - 1, a.k).astype(int)]
        if s % (a.bs * 50) == 0:
            print(f"{s}/{N} {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, h=H)
    print("done", N, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
