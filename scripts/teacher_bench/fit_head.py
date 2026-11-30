"""Re-fit the codec rhythm head (per-sample Linear(d,6)) on frozen backbone features, with or without
teacher distillation, and write bench-ready predictions + a full checkpoint.

    python scripts/teacher_bench/fit_head.py --pool data/cache/teacher_bench/pool \
        --sfeat data/cache/teacher_bench/student --scratch S --name v6h-kd --teacher ens-probe --lam 1.0
  --teacher none          hard labels only (isolates the "new training data" effect)
  --teacher <probe name>  hard CE + lam * soft CE to the teacher's out-of-fold probe distribution
  --orig                  no training: original v6 head on the k-subsampled features (approximation check)
Loss per window = mean over its k feature samples (the codec trains the head per sample with the window
label broadcast). Sources get equal sampling mass. Init = codec_v6 head.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BENCH = ["code_test", "ptbxl_fold10", "ptbxl_id9", "vitaldb", "hannun2019_test", "lydus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--sfeat", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="openecg/models/codec_v6.pt")
    ap.add_argument("--student", default="codec_v6")
    ap.add_argument("--teacher", default="none")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=1.0, help="temperature applied to teacher probs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--orig", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    pool, sf = Path(a.pool), Path(a.sfeat)
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    W0 = blob["model_state"]["rhythm_sample.weight"].float(); b0 = blob["model_state"]["rhythm_sample.bias"].float()
    head = torch.nn.Linear(W0.shape[1], 6)
    with torch.no_grad():
        head.weight.copy_(W0); head.bias.copy_(b0)

    if not a.orig:
        srcs = sorted(p.stem for p in pool.glob("*.npz") if not p.stem.startswith("probe_"))
        H, Y, Q, w = [], [], [], []
        if a.teacher != "none":
            pz = np.load(pool / f"probe_{a.teacher}.npz")
            qall, qsrc = pz["probs"], pz["src"]
        for s in srcs:
            y = np.load(pool / f"{s}.npz")["y6"]
            h = np.load(sf / f"pool_{s}__{a.student}.npz")["h"]
            H.append(h); Y.append(y); w.append(np.full(len(y), 1.0 / len(y)))
            q = np.full((len(y), 6), -1.0, np.float32)
            if a.teacher != "none":
                qs = qall[qsrc == s]; assert len(qs) == len(y), (s, len(qs), len(y))
                if a.T != 1.0:
                    qs = qs ** (1 / a.T); qs = qs / qs.sum(1, keepdims=True)
                q[:, :qs.shape[1]] = qs; q[:, qs.shape[1]:] = 0
            Q.append(q)
        H = torch.from_numpy(np.concatenate(H)); Y = torch.from_numpy(np.concatenate(Y)).long()
        Q = torch.from_numpy(np.concatenate(Q)); w = np.concatenate(w)
        use = (Y >= 0) | (Q[:, 0] >= 0)
        idx_all = torch.nonzero(use).squeeze(1)
        p = torch.from_numpy(w[use.numpy()] / w[use.numpy()].sum())
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
        bs, steps = 512, max(1, len(idx_all) // 512)
        for ep in range(a.epochs):
            tot = 0.0
            for _ in range(steps):
                ii = idx_all[torch.multinomial(p, bs, replacement=True)]
                logp = F.log_softmax(head(H[ii].float()), -1)           # (B,k,6)
                y, q = Y[ii], Q[ii]
                hard = y >= 0
                loss = torch.zeros(())
                if hard.any():
                    loss = loss + F.nll_loss(logp[hard].transpose(1, 2),
                                             y[hard][:, None].expand(-1, logp.shape[1]))
                soft = q[:, 0] >= 0
                if soft.any() and a.lam > 0:
                    loss = loss + a.lam * (-(q[soft][:, None, :] * logp[soft]).sum(-1).mean())
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
            if ep % 5 == 4 or ep == a.epochs - 1:
                print(f"ep {ep + 1} loss {tot / steps:.4f}", flush=True)

    sc = Path(a.scratch)
    with torch.no_grad():
        for ds in BENCH:
            f = sf / f"{ds}__{a.student}.npz"
            if not f.exists():
                print("missing", f); continue
            lo = head(torch.from_numpy(np.load(f)["h"]).float())       # (N,k,6)
            probs = torch.softmax(lo, -1).mean(1).numpy()
            am = lo.argmax(-1).numpy()
            pred = np.array([np.bincount(r, minlength=6).argmax() for r in am])
            np.savez(sc / f"{ds}__{a.name}.npz", probs=probs.astype(np.float32), pred=pred)
    if a.save_ckpt:
        nb = dict(blob); ms = dict(blob["model_state"])
        ms["rhythm_sample.weight"] = head.weight.detach().clone(); ms["rhythm_sample.bias"] = head.bias.detach().clone()
        nb["model_state"] = ms; nb["note"] = f"{blob.get('note', '')} | rhythm head re-fit: {a.name}"
        out = Path("data/cache/teacher_bench/ckpt"); out.mkdir(parents=True, exist_ok=True)
        torch.save(nb, out / f"{a.name}.pt"); print("saved", out / f"{a.name}.pt")
    print("done", a.name)


if __name__ == "__main__":
    main()
