"""Stage 3: fine-tune codec_v6 (upper backbone + heads) with teacher distillation on the rhythm head while
self-distilling the frame and beat heads to the frozen original v6 (so delineation/beat are preserved without
re-assembling their original training data). Runs inside a kgpu job.

    python kd_finetune.py --ckpt codec_v6.pt --pool pool --probe pool/probe_ens-probe.npz \
        --vent rdb_vent.npz --ludb ludb_val.npz --out OUT [--unfreeze upper|all] [--lam-kd 1] [--lam-self 1]

Rhythm loss (per sample over the active region, window label broadcast like the codec trainer):
  hard CE on labelled windows (pool y6, rdb_vent = ventricular)  +  lam_kd * soft CE to the teacher probe
  (out-of-fold for labelled pool windows)  [vent windows: no teacher].
Self-distillation: lam_self * (KL(frame_ref || frame) + KL(beat_ref || beat)) on every window.
Validation each epoch: 5% patient-held-out pool slice (rhythm window macro-F1 over sinus/avb/afib/bbb + AF AUROC)
and LUDB-val frame boundary macro-F1 (Martinez tolerances, as the model card). Checkpoints: last.pt, best.pt
(best rhythm val macro-F1 among epochs whose LUDB boundary F1 >= v6 - --frame-tol). Resumes from last.pt.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import openecg
from openecg import eval as ee

TOL = {"p_on": 50, "p_off": 50, "qrs_on": 40, "qrs_off": 40, "t_on": 50, "t_off": 100}


def to_boundaries(per_sample):
    arr = ee.fold_paced_to_qrs(per_sample.astype(np.uint8))
    out = {k: [] for k in TOL}; name = {1: "p", 2: "qrs", 3: "t"}; prev = 0
    for i, c in enumerate(arr):
        c = int(c)
        if c != prev:
            if prev in name: out[f"{name[prev]}_off"].append(i - 1)
            if c in name: out[f"{name[c]}_on"].append(i)
        prev = c
    if prev in name: out[f"{name[prev]}_off"].append(len(arr) - 1)
    return out


def boundary_f1(preds, lbl):
    pb = {k: [] for k in TOL}; tb = {k: [] for k in TOL}; off = 0
    for r in range(len(preds)):
        p, t = to_boundaries(preds[r]), to_boundaries(lbl[r])
        for k in TOL:
            pb[k] += [i + off for i in p[k]]; tb[k] += [i + off for i in t[k]]
        off += preds.shape[1] + 100_000
    f = []
    for k in TOL:
        r = ee.boundary_error(pb[k], tb[k], tolerance_ms=TOL[k], fs=500)
        se, ppv = r["sensitivity"], r["ppv"]; f.append(2 * se * ppv / (se + ppv) if se + ppv else 0.0)
    return float(np.mean(f))


def rn(W):
    return np.stack([openecg.rank_normalize(np.asarray(w, np.float32)) for w in W]).astype(np.float16)


def auroc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    P = y.sum(); N = len(y) - P
    return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N)) if P and N else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--sources", nargs="*", default=["ptbxl_train", "lydus_train", "code15_p0"])
    ap.add_argument("--probe", default="")
    ap.add_argument("--vent", default="")
    ap.add_argument("--vent-mass", type=float, default=0.3)
    ap.add_argument("--extra", default="", help="hard-labelled extra windows npz (signals,y6,clu), e.g. Holter")
    ap.add_argument("--extra-mass", type=float, default=0.5)
    ap.add_argument("--lam-rself", type=float, default=0.0, help="rhythm self-distillation KL to frozen v6")
    ap.add_argument("--extra-val", default="", help="held-out extra windows: logged + gates best.pt")
    ap.add_argument("--extra-tol", type=float, default=0.02, help="extra-val macro-F1 must be >= v6 - tol")
    ap.add_argument("--ludb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unfreeze", default="upper", choices=["upper", "all"])
    ap.add_argument("--lam-kd", type=float, default=1.0)
    ap.add_argument("--lam-self", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--frame-tol", type=float, default=0.005)
    ap.add_argument("--max-minutes", type=float, default=105)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N windows per source")
    a = ap.parse_args()
    t_start = time.time()
    dev = a.device
    torch.manual_seed(0); rng = np.random.default_rng(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    pool = Path(a.pool)
    S, Y, Q, ACT, SRC, CLU = [], [], [], [], [], []
    qz = np.load(a.probe) if a.probe else None
    for si, s in enumerate(a.sources):
        z = dict(np.load(pool / f"{s}.npz"))
        if a.limit:
            z = {k: v[:a.limit] for k, v in z.items()}
        n = len(z["y6"])
        S.append(rn(z["windows"])); Y.append(z["y6"].astype(np.int64)); ACT.append(np.asarray(z["active"]).astype(int))
        SRC.append(np.full(n, si)); CLU.append(z["clu"].astype(np.int64) + si * 10**12)
        q = np.full((n, 6), -1, np.float32)
        if qz is not None:
            qs = qz["probs"][qz["src"] == s][:n]
            q[:, :qs.shape[1]] = qs; q[:, qs.shape[1]:] = 0
        Q.append(q)
        print(f"loaded {s} n={n} {time.time() - t_start:.0f}s", flush=True)
    if a.vent:
        z = dict(np.load(a.vent))
        if a.limit:
            z = {k: v[:a.limit] for k, v in z.items()}
        n = len(z["signals"])
        S.append(rn(z["signals"])); Y.append(np.full(n, 5)); ACT.append(np.full(n, 5000))
        SRC.append(np.full(n, len(a.sources))); CLU.append(np.arange(n) + 99 * 10**12); Q.append(np.full((n, 6), -1, np.float32))
    if a.extra:
        z = dict(np.load(a.extra)); n = len(z["y6"])
        S.append(rn(z["signals"])); Y.append(z["y6"].astype(np.int64)); ACT.append(np.full(n, 5000))
        SRC.append(np.full(n, len(a.sources) + 1)); CLU.append(z["clu"].astype(np.int64) + 98 * 10**12)
        Q.append(np.full((n, 6), -1, np.float32)); print(f"extra {a.extra} n={n}", flush=True)
    S, Y, Q, ACT = np.concatenate(S), np.concatenate(Y), np.concatenate(Q), np.concatenate(ACT)
    SRC, CLU = np.concatenate(SRC), np.concatenate(CLU)
    # patient-held-out 5% val slice (pool sources only)
    uc = np.unique(CLU); hold = set(rng.choice(uc, max(1, len(uc) // 20), replace=False).tolist())
    is_val = np.array([c in hold for c in CLU]) & (SRC < len(a.sources))
    tr = np.where(~is_val & ((Y >= 0) | (Q[:, 0] >= 0)))[0]; va = np.where(is_val & np.isin(Y, [0, 1, 3, 4]))[0]
    w = np.zeros(len(Y))
    for si in np.unique(SRC[tr]):
        mass = {len(a.sources): a.vent_mass, len(a.sources) + 1: a.extra_mass}.get(si, 1.0)
        m = tr[SRC[tr] == si]; w[m] = mass / len(m)
    p_tr = w[tr] / w[tr].sum()
    print(f"train {len(tr)} val {len(va)}", flush=True)
    L = np.load(a.ludb); lsig = rn(L["signals"]); llbl = L["labels"].astype(np.uint8)
    if a.limit:
        lsig, llbl = lsig[:a.limit], llbl[:a.limit]

    # ---------------- models ----------------
    model = openecg.load_codec(a.ckpt, device="cpu"); model = copy.deepcopy(model).to(dev)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters(): p.requires_grad = False
    heads = ("head_sample.", "beat_sample.", "rhythm_sample.")
    body = ("upper_transformer.", "refine.") if a.unfreeze == "upper" else ("",)
    pg_head, pg_body = [], []
    for n_, p in model.named_parameters():
        if n_.startswith(heads): p.requires_grad = True; pg_head.append(p)
        elif n_.startswith(body): p.requires_grad = True; pg_body.append(p)
        else: p.requires_grad = False
    print(f"trainable body {sum(p.numel() for p in pg_body)} heads {sum(p.numel() for p in pg_head)}", flush=True)
    opt = torch.optim.AdamW([{"params": pg_body, "lr": a.lr}, {"params": pg_head, "lr": a.lr_head}], weight_decay=1e-4)
    ep0, best, hist = 0, -1.0, []
    if (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); ep0, best, hist = st["ep"], st["best"], st["hist"]
        print(f"resumed at epoch {ep0}", flush=True)
    lead0 = lambda n: torch.zeros(n, dtype=torch.long, device=dev)

    @torch.no_grad()
    def frame_f1(m):
        m.eval(); P = []
        for i in range(0, len(lsig), 64):
            P.append(m(torch.from_numpy(lsig[i:i + 64].astype(np.float32)).to(dev), lead0(len(lsig[i:i + 64])))[0]
                     .argmax(-1).cpu().numpy())
        return boundary_f1(np.concatenate(P).astype(np.uint8), llbl)

    @torch.no_grad()
    def rhythm_val(m):
        m.eval(); pr, pa = [], []
        for i in range(0, len(va), 64):
            ii = va[i:i + 64]
            lo = m(torch.from_numpy(S[ii].astype(np.float32)).to(dev), lead0(len(ii)))[2].float()
            p = torch.softmax(lo, -1).cpu().numpy(); am = lo.argmax(-1).cpu().numpy()
            for j, k in enumerate(ii):
                n = ACT[k]; pa.append(p[j, :n].mean(0)); pr.append(np.bincount(am[j, :n], minlength=6).argmax())
        pr, pa, y = np.array(pr), np.array(pa), Y[va]
        f1 = []
        for c in (0, 1, 3, 4):
            tp = ((pr == c) & (y == c)).sum(); f1.append(2 * tp / max(1, (pr == c).sum() + (y == c).sum()))
        return float(np.mean(f1)), auroc((y == 3).astype(int), pa[:, 3]), {c: auroc((y == c).astype(int), pa[:, c]) for c in (1, 4)}

    if a.extra_val:
        z = np.load(a.extra_val); xs, xy = rn(z["signals"]), z["y6"].astype(np.int64)

    @torch.no_grad()
    def extra_val(m):
        if not a.extra_val:
            return 1.0, 1.0
        m.eval(); P = []
        for i in range(0, len(xs), 64):
            P.append(torch.softmax(m(torch.from_numpy(xs[i:i + 64].astype(np.float32)).to(dev),
                                     lead0(len(xs[i:i + 64])))[2].float(), -1).mean(1).cpu().numpy())
        P = np.concatenate(P); pr = P.argmax(1)
        f1 = [2 * ((pr == c) & (xy == c)).sum() / max(1, (pr == c).sum() + (xy == c).sum()) for c in np.unique(xy)]
        return float(np.mean(f1)), auroc((xy == 3).astype(int), P[:, 3])

    f_ref = frame_f1(ref); r_ref = rhythm_val(ref); x_ref = extra_val(ref)
    print(f"[ref v6] extra-val macroF1 {x_ref[0]:.4f} AF-AUROC {x_ref[1]:.4f}", flush=True)
    print(f"[ref v6] ludb boundary F1 {f_ref:.4f}  val rhythm macroF1 {r_ref[0]:.4f} AF-AUROC {r_ref[1]:.4f} "
          f"avb/bbb AUROC {r_ref[2]}", flush=True)

    T = 5000
    tidx = torch.arange(T, device=dev)
    for ep in range(ep0, a.epochs):
        model.train(); t0 = time.time(); tot = np.zeros(3)
        for st_ in range(a.steps):
            ii = tr[rng.choice(len(tr), a.bs, p=p_tr)]
            x = torch.from_numpy(S[ii].astype(np.float32)).to(dev)
            y = torch.from_numpy(Y[ii]).to(dev); q = torch.from_numpy(Q[ii]).to(dev)
            act = torch.from_numpy(ACT[ii]).to(dev); mask = (tidx[None] < act[:, None]).float()   # (B,T)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                fr, bt, rh = model(x, lead0(len(ii)))
                with torch.no_grad():
                    fr0, bt0, rh0 = ref(x, lead0(len(ii)))
            fr, bt, rh, fr0, bt0, rh0 = fr.float(), bt.float(), rh.float(), fr0.float(), bt0.float(), rh0.float()
            logp = F.log_softmax(rh, -1)                                                   # (B,T,6)
            msum = mask.sum(1).clamp(min=1)
            hard = (y >= 0).float()
            ce = -(logp.gather(-1, y.clamp(min=0)[:, None, None].expand(-1, T, 1)).squeeze(-1) * mask).sum(1) / msum
            l_hard = (ce * hard).sum() / hard.sum().clamp(min=1)
            soft = (q[:, 0] >= 0).float()
            sce = -((q[:, None, :] * logp).sum(-1) * mask).sum(1) / msum
            l_kd = (sce * soft).sum() / soft.sum().clamp(min=1)
            kl = lambda s, t: (F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                                        reduction="none").sum(-1)).mean()
            l_self = kl(fr, fr0) + kl(bt, bt0)
            if a.lam_rself > 0:
                klr = F.kl_div(F.log_softmax(rh, -1), F.log_softmax(rh0, -1), log_target=True, reduction="none").sum(-1)
                l_self = l_self + a.lam_rself / max(a.lam_self, 1e-9) * ((klr * mask).sum(1) / msum).mean()
            loss = l_hard + a.lam_kd * l_kd + a.lam_self * l_self
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += [float(l_hard), float(l_kd), float(l_self)]
        ff = frame_f1(model); rv = rhythm_val(model); xv = extra_val(model)
        ok = ff >= f_ref - a.frame_tol and xv[0] >= x_ref[0] - a.extra_tol; imp = ok and rv[0] > best
        rec = dict(ep=ep + 1, hard=tot[0] / a.steps, kd=tot[1] / a.steps, self=tot[2] / a.steps, ludb_f1=ff,
                   val_f1=rv[0], val_af_auroc=rv[1], val_auroc=rv[2], xval_f1=xv[0], xval_af_auroc=xv[1], sec=time.time() - t0)
        hist.append(rec)
        print(f"[ep {ep + 1}] {'+' if imp else ' '} " + json.dumps(rec), flush=True)
        if imp:
            best = rv[0]
            blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
            blob["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            blob["note"] = f"{blob.get('note', '')} | stage3 KD fine-tune ep{ep + 1}: {vars(a)}"
            torch.save(blob, out / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), ep=ep + 1, best=best, hist=hist), out / "last.pt")
        (out / "hist.json").write_text(json.dumps(dict(ref=dict(ludb_f1=f_ref, val=r_ref, xval=x_ref), hist=hist), indent=1,
                                                  default=str))
        if (time.time() - t_start) / 60 > a.max_minutes:
            print("time budget reached; resume on requeue", flush=True); break
    print("FT_DONE", flush=True)


if __name__ == "__main__":
    main()
