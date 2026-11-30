"""Score one teacher model on the dumped bench windows (runs inside a kgpu job).

    python score_teacher.py --teacher ecgfounder1 --win-dir WIN --out-dir OUT
        [--ecgfounder-ckpt /models/PKUDigitalHealth/ECGFounder/1_lead_ECGFounder.pth]
        [--carmen-repo CARMEN-repo --carmen-ckpt carmen-base.pt --carmen-head head.npz]

Input  WIN/<dataset>.npz : windows (N,5000) lead II @ 500 Hz, active (N,)
Output OUT/<dataset>__<teacher>.npz : logits (N,K) raw teacher outputs, feats (N,D) pooled features (fp16)
Teachers
  ecgfounder1   ECGFounder 1-lead Net1D (trained on lead I; fed lead II here), 150 sigmoid labels.
                Preprocessing as in the authors' dataset.py: 50 Hz notch, 0.67-40 Hz band-pass,
                0.4 s median baseline removal, z-score.
  carmen-*      CARMEN frozen encoder (100 Hz, mV, 10 s -> 40 patch tokens), mean-pooled, then the
                17-label MIMIC logistic head (carmen_base_mimic17_head.npz) when given.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample_poly, sosfiltfilt


def ecgfounder_prep(x, fs=500):
    b, a = iirnotch(50, 30, fs)
    y = filtfilt(b, a, x)
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    y = filtfilt(b, a, y)
    y = y - medfilt(y, int(0.4 * fs) + 1)
    return (y - y.mean()) / (y.std() + 1e-8)


def run_ecgfounder(a, W, act, dev):
    sys.path.insert(0, a.ecgfounder_src)
    from net1d import Net1D
    m = Net1D(in_channels=1, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
              verbose=False, use_bn=False, use_do=False, n_classes=150)
    sd = torch.load(a.ecgfounder_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    print("load", m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}), flush=True)
    m.return_features = True
    m.to(dev).eval()
    logits, feats = [], []
    for s in range(0, len(W), a.bs):
        x = np.stack([ecgfounder_prep(w.astype(np.float64)) for w in W[s:s + a.bs]]).astype(np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lo, f = m(torch.from_numpy(x)[:, None].to(dev))
        logits.append(lo.float().cpu().numpy()); feats.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(logits), np.concatenate(feats)


def run_carmen(a, W, act, dev):
    sys.path.insert(0, a.carmen_repo)
    from carmen import DownstreamModelWrapper, make_batch
    w = DownstreamModelWrapper(a.carmen_ckpt, device=dev)
    sos = butter(4, [0.5, 40.0], btype="band", fs=500, output="sos")      # as in examples/03
    head = np.load(a.carmen_head) if a.carmen_head else None
    logits, feats = [], []
    for s in range(0, len(W), a.bs):
        xs = []
        for w5 in W[s:s + a.bs]:                                          # full 10 s (zero tail if short)
            xs.append(torch.from_numpy(resample_poly(sosfiltfilt(sos, w5.astype(np.float64)), 1, 5)
                                       .astype(np.float32)))
        # one window per packed row: rows default to the sum of all lengths, which would pool windows together
        b = make_batch([("ecg", x) for x in xs], patch_size=w.patch_size, collate_mode="ci",
                       max_length=len(xs[0]) + w.patch_size)
        f = w.extract_features(b).float().cpu().numpy()
        assert len(f) == len(xs), (len(f), len(xs))
        feats.append(f.astype(np.float16))
        if head is not None:
            z = (f - head["mu"]) / head["sd"]
            logits.append(z @ head["W"].T + head["b"])
    return (np.concatenate(logits) if logits else np.zeros((len(W), 0), np.float32)), np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--win-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--ecgfounder-src", default="ECGFounder")
    ap.add_argument("--ecgfounder-ckpt", default="/models/PKUDigitalHealth/ECGFounder/1_lead_ECGFounder.pth")
    ap.add_argument("--carmen-repo", default="CARMEN-repo")
    ap.add_argument("--carmen-ckpt")
    ap.add_argument("--carmen-head")
    ap.add_argument("--carmen-scale", nargs="*", default=["hannun2019_test=0.0013", "lydus=0.141"],
                    help="dataset=factor to bring non-mV windows to ~mV (median p2p matched to 1.2 mV): Hannun is "
                         "raw ADC counts, lydus is per-record z-scored")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.win_dir).glob("*.npz"))
    if a.datasets:
        files = [f for f in files if f.stem in a.datasets]
    run = run_ecgfounder if a.teacher == "ecgfounder1" else run_carmen
    for f in files:
        dst = out / f"{f.stem}__{a.teacher}.npz"
        if dst.exists():
            continue
        z = np.load(f); t0 = time.time()
        W = z["windows"]
        sc = dict(kv.split("=") for kv in a.carmen_scale).get(f.stem) if a.teacher.startswith("carmen") else None
        if sc:
            W = W * float(sc); print(f"{f.stem}: scaled by {sc} for CARMEN (mV input)", flush=True)
        lo, fe = run(a, W, z["active"], dev)
        np.savez(dst, logits=lo.astype(np.float32), feats=fe)
        print(f"{f.stem} {a.teacher} N={len(lo)} {time.time() - t0:.0f}s", flush=True)
    print("TEACHER_DONE", flush=True)


if __name__ == "__main__":
    main()
